"""Replace only the image field written to Mammoth's official replay buffer."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
CLASS_PATTERN = re.compile(r'class_(\d+)', re.IGNORECASE)

# These implementations store only examples and labels in their Mammoth
# Buffer.  Methods such as DER++ are deliberately excluded: their stored
# logits belong to the original real image and cannot be kept unchanged after
# replacing that image with a distilled one.
SOURCE_ONLY_MODELS = frozenset({'er', 'er_ace', 'er_ace_lider'})


def parse_task_sizes(value: str | Sequence[int]) -> List[int]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(',') if part.strip()]
        sizes = [int(part) for part in parts]
    else:
        sizes = [int(part) for part in value]
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f'task sizes must be positive integers, got {sizes!r}')
    return sizes


def resolve_export_root(configured_root: str, seed: int, dataset: str) -> Path:
    if not configured_root:
        raise ValueError('--distilled-root is required for distilled replay')
    formatted = str(configured_root).format(seed=seed, dataset=dataset)
    base = Path(formatted).expanduser()
    candidates = (
        base,
        base / f'seed_{seed}',
        base / 'lgm_official' / f'seed_{seed}',
    )
    for candidate in candidates:
        if (candidate / 'task_00').is_dir():
            return candidate.resolve()
    return candidates[0].resolve()


def _image_files(per_class: Path) -> List[Path]:
    if not per_class.is_dir():
        return []
    return sorted(
        path for path in per_class.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _select_per_class_dir(task_dir: Path) -> Tuple[Path, List[Path]]:
    for export_dir in (task_dir, task_dir / 'final', task_dir / 'latest'):
        per_class = export_dir / 'per_class'
        paths = _image_files(per_class)
        if paths:
            return per_class, paths
    raise FileNotFoundError(
        f'No distilled replay PNGs found for {task_dir}. Expected a non-empty '
        f'per_class directory in the task root, final, or latest export.'
    )


def _manifest_labels(export_dir: Path) -> Optional[List[int]]:
    manifest_path = export_dir / 'manifest.json'
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'Cannot read {manifest_path}: {exc}') from exc
    labels = payload.get('labels')
    if labels is None:
        return None
    if not isinstance(labels, list):
        raise ValueError(f'{manifest_path} labels must be a list')
    return [int(label) for label in labels]


class DistilledImageCatalog:
    """Strict, auditable mapping from global class labels to generated PNGs."""

    def __init__(
        self,
        configured_root: str,
        seed: int,
        dataset: str,
        task_sizes: Sequence[int],
        label_mode: str = 'local',
        audit_file: Optional[str] = None,
    ) -> None:
        self.seed = int(seed)
        self.dataset = str(dataset)
        self.task_sizes = parse_task_sizes(task_sizes)
        self.label_mode = str(label_mode).lower()
        if self.label_mode not in {'local', 'global'}:
            raise ValueError('label mode must be local or global')
        self.root = resolve_export_root(configured_root, self.seed, self.dataset)
        self.audit_file = Path(audit_file).expanduser().resolve() if audit_file else None
        self.task_offsets: List[int] = []
        offset = 0
        for task_size in self.task_sizes:
            self.task_offsets.append(offset)
            offset += task_size
        self.total_classes = offset
        # Keep the on-disk task-local namespace explicit. In particular,
        # class_000 below task_01 must never be merged with class_000 below
        # task_00. Mammoth labels are converted back to (task, local label)
        # only when a buffer batch is written.
        self.paths_by_task_local: Dict[Tuple[int, int], List[Path]] = defaultdict(list)
        self.per_class_dirs: List[Path] = []
        self._next_by_task_local: Counter[Tuple[int, int]] = Counter()
        self._read_counts: Counter[str] = Counter()
        self._cache: Dict[Tuple[str, int, int], torch.Tensor] = {}
        self._replacement_count = 0
        self._load_and_validate()

    def _load_and_validate(self) -> None:
        class_offset = 0
        for task_id, task_size in enumerate(self.task_sizes):
            task_dir = self.root / f'task_{task_id:02d}'
            per_class, paths = _select_per_class_dir(task_dir)
            self.per_class_dirs.append(per_class.resolve())

            filename_matches = [CLASS_PATTERN.search(path.stem) for path in paths]
            if all(match is not None for match in filename_matches):
                # Generated per_class PNG filenames are authoritative. A
                # manifest describes tensor save order, which is not
                # necessarily the same as lexicographic path order after
                # adaptive IPC changes; stale PNGs can also make its length
                # differ. Neither case should corrupt valid local labels.
                labels_from_manifest = None
                label_source = 'filename'
            elif not any(match is not None for match in filename_matches):
                labels_from_manifest = _manifest_labels(per_class.parent)
                if labels_from_manifest is None or len(labels_from_manifest) != len(paths):
                    raise ValueError(
                        f'{per_class} filenames do not contain class_XXX labels, so '
                        f'manifest.json must provide exactly {len(paths)} labels'
                    )
                label_source = 'manifest'
            else:
                raise ValueError(
                    f'{per_class} mixes class_XXX filenames with unlabeled filenames; '
                    f'use one consistent task-local format'
                )

            for index, path in enumerate(paths):
                match = filename_matches[index]
                if match is not None:
                    raw_label = int(match.group(1))
                else:
                    raw_label = labels_from_manifest[index]

                if self.label_mode == 'local':
                    if not 0 <= raw_label < task_size:
                        raise ValueError(
                            f'{path} has local label {raw_label}, expected '
                            f'[0, {task_size - 1}] for task {task_id}'
                        )
                    local_label = raw_label
                else:
                    if not class_offset <= raw_label < class_offset + task_size:
                        raise ValueError(
                            f'{path} has global label {raw_label}, expected '
                            f'[{class_offset}, {class_offset + task_size - 1}] '
                            f'for task {task_id}'
                        )
                    local_label = raw_label - class_offset

                # Validate every file up front. A corrupt PNG must stop the run
                # before the expensive training job starts.
                try:
                    with Image.open(path) as image:
                        image.convert('RGB').load()
                except (OSError, ValueError) as exc:
                    raise ValueError(f'Unreadable distilled replay image {path}: {exc}') from exc
                self.paths_by_task_local[(int(task_id), int(local_label))].append(path.resolve())

            missing = [
                local_label for local_label in range(task_size)
                if not self.paths_by_task_local[(task_id, local_label)]
            ]
            if missing:
                raise FileNotFoundError(
                    f'{per_class} has no distilled image for task-local labels {missing} '
                    f'(task={task_id}, label_source={label_source})'
                )
            class_offset += task_size

    @property
    def num_images(self) -> int:
        return sum(len(paths) for paths in self.paths_by_task_local.values())

    def global_to_task_local(self, global_label: int) -> Tuple[int, int]:
        """Convert Mammoth's global incremental label to the PNG namespace."""

        global_label = int(global_label)
        if not 0 <= global_label < self.total_classes:
            raise ValueError(
                f'Mammoth global label {global_label} is outside '
                f'[0, {self.total_classes - 1}]'
            )
        task_id = bisect_right(self.task_offsets, global_label) - 1
        local_label = global_label - self.task_offsets[task_id]
        if local_label >= self.task_sizes[task_id]:
            raise ValueError(
                f'Cannot map Mammoth global label {global_label} to task-local space'
            )
        return int(task_id), int(local_label)

    def _read_tensor(self, path: Path, height: int, width: int) -> torch.Tensor:
        key = (str(path), int(height), int(width))
        if key not in self._cache:
            with Image.open(path) as image:
                image = image.convert('RGB')
                if image.size != (width, height):
                    resampling = getattr(Image, 'Resampling', Image).BICUBIC
                    image = image.resize((width, height), resample=resampling)
                array = np.asarray(image, dtype=np.float32).copy() / 255.0
            self._cache[key] = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        self._read_counts[str(path)] += 1
        return self._cache[key]

    def replace_examples(self, examples: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if examples.ndim != 4:
            raise ValueError(
                f'Expected Mammoth buffer examples in NCHW format, got {tuple(examples.shape)}'
            )
        if examples.shape[1] != 3:
            raise ValueError(f'Only RGB replay is supported, got {examples.shape[1]} channels')
        label_list = torch.as_tensor(labels).detach().cpu().long().view(-1).tolist()
        if len(label_list) != examples.shape[0]:
            raise ValueError('Replay example and label batch sizes differ')

        height, width = int(examples.shape[-2]), int(examples.shape[-1])
        replacements = []
        for global_label in label_list:
            task_id, local_label = self.global_to_task_local(global_label)
            key = (task_id, local_label)
            candidates = self.paths_by_task_local.get(key, [])
            if not candidates:
                raise FileNotFoundError(
                    f'No distilled replay image for Mammoth global label {global_label}: '
                    f'task={task_id}, local_label={local_label}, root={self.root}'
                )
            position = self._next_by_task_local[key] % len(candidates)
            self._next_by_task_local[key] += 1
            replacements.append(self._read_tensor(candidates[position], height, width))

        self._replacement_count += len(replacements)
        if not replacements:
            return examples
        return torch.stack(replacements).to(device=examples.device, dtype=examples.dtype)

    def audit_payload(self, status: str, extra: Optional[Mapping] = None) -> dict:
        payload = {
            'status': str(status),
            'replay_source': 'distilled',
            'direct_png_read': True,
            'root': str(self.root),
            'seed': self.seed,
            'dataset': self.dataset,
            'task_sizes': list(self.task_sizes),
            'label_mode_on_disk': self.label_mode,
            'buffer_label_mode': 'global_incremental',
            'label_mapping': [
                {
                    'task_id': task_id,
                    'global_offset': self.task_offsets[task_id],
                    'global_range': [
                        self.task_offsets[task_id],
                        self.task_offsets[task_id] + self.task_sizes[task_id] - 1,
                    ],
                    'local_range': [0, self.task_sizes[task_id] - 1],
                }
                for task_id in range(len(self.task_sizes))
            ],
            'num_unique_images': self.num_images,
            'num_buffer_image_replacements': self._replacement_count,
            'per_class_directories': [str(path) for path in self.per_class_dirs],
            'path_read_counts': dict(sorted(self._read_counts.items())),
        }
        if extra:
            payload.update(dict(extra))
        return payload

    def write_audit(self, status: str, extra: Optional[Mapping] = None) -> None:
        if self.audit_file is None:
            return
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        self.audit_file.write_text(
            json.dumps(self.audit_payload(status, extra), indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )


def install_distilled_buffer(catalog: DistilledImageCatalog, model_name: str):
    """Patch the Buffer symbol before Mammoth imports the selected model."""

    normalized_model = str(model_name).strip().lower().replace('-', '_')
    if normalized_model not in SOURCE_ONLY_MODELS:
        supported = ', '.join(sorted(SOURCE_ONLY_MODELS))
        raise ValueError(
            f'{model_name!r} is not a valid source-only replay comparison. '
            f'Supported models: {supported}. Methods with image-dependent '
            f'buffer metadata (for example DER++ logits) are intentionally rejected.'
        )

    import utils.buffer as mammoth_buffer

    official_buffer = mammoth_buffer.Buffer
    if getattr(official_buffer, '_distilled_source_only_patch', False):
        raise RuntimeError('Mammoth Buffer has already been patched in this process')

    class DistilledReplayBuffer(official_buffer):
        _distilled_source_only_patch = True

        def add_data(
            self,
            examples,
            labels=None,
            logits=None,
            task_labels=None,
            attention_maps=None,
            true_labels=None,
            sample_selection_scores=None,
        ):
            if labels is None:
                raise ValueError('Distilled replay requires labels for every buffer image')
            auxiliary = {
                'logits': logits,
                'task_labels': task_labels,
                'attention_maps': attention_maps,
                'true_labels': true_labels,
                'sample_selection_scores': sample_selection_scores,
            }
            used_auxiliary = [name for name, value in auxiliary.items() if value is not None]
            if used_auxiliary:
                raise RuntimeError(
                    'Source-only distilled replay cannot preserve image-dependent '
                    f'buffer metadata: {used_auxiliary}. Refusing an invalid comparison.'
                )
            distilled_examples = catalog.replace_examples(examples, labels)
            return super().add_data(examples=distilled_examples, labels=labels)

    DistilledReplayBuffer.__name__ = 'DistilledReplayBuffer'
    DistilledReplayBuffer.__qualname__ = 'DistilledReplayBuffer'
    mammoth_buffer.Buffer = DistilledReplayBuffer
    return official_buffer, DistilledReplayBuffer
