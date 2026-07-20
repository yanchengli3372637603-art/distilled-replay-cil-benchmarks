"""Load distilled replay samples from the generator's on-disk exports.

The original project only consumed ``data.pth`` bundles from a hard-coded log
directory.  The benchmark adapters default to the actual PNG files under each
task's ``per_class`` directory so the replay input is explicit and auditable.
Tensor bundles remain supported for backwards compatibility.
"""

import json
import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
CLASS_PATTERN = re.compile(r'class_(\d+)', re.IGNORECASE)


class DistilledReplayDataset(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, trsf: Optional[Callable] = None, task_ids: Optional[torch.Tensor] = None):
        assert len(images) == len(labels), 'Data size error!'
        self.images = images.detach().cpu().float()
        self.labels = labels.detach().cpu().long()
        if task_ids is None:
            task_ids = torch.full((len(self.labels),), -1, dtype=torch.long)
        self.task_ids = torch.as_tensor(task_ids).detach().cpu().long().view(-1)
        if len(self.task_ids) != len(self.labels):
            raise ValueError('Task-id count does not match number of replay labels')
        self.trsf = trsf

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].clamp(0, 1)
        image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255.0).round().astype('uint8'))
        if self.trsf is not None:
            image = self.trsf(image)
        label = int(self.labels[idx].item())
        task_id = int(self.task_ids[idx].item())
        return idx, image, label, task_id


def resolve_distilled_replay_root(configured_dir: str, seed, dataset: Optional[str] = None) -> Path:
    """Resolve a user-provided path to the directory containing ``task_XX``.

    Accepted inputs include a seed directory itself, its ``lgm_official``
    parent, or a format string containing ``{seed}`` and ``{dataset}``.
    Resolution is deterministic even before the requested task is generated.
    """

    if not configured_dir:
        raise ValueError('distilled_replay_dir must be set when replay_data_source="distilled"')

    formatted = str(configured_dir).format(seed=seed, dataset=dataset or '')
    base = Path(formatted).expanduser()
    candidates = [
        base,
        base / f'seed_{seed}',
        base / 'lgm_official' / f'seed_{seed}',
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob('task_*')):
            return candidate.resolve()
    return candidates[0].resolve()


def _find_bundle(task_dir: Path) -> Optional[Path]:
    # Prefer canonical exports over transient checkpoints.
    candidates = [
        task_dir / 'data.pth',
        task_dir / 'final' / 'data.pth',
        task_dir / 'latest' / 'data.pth',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _find_image_export(task_dir: Path) -> Optional[Path]:
    # Prefer the root canonical export, matching _find_bundle's precedence.
    for candidate in (task_dir, task_dir / 'final', task_dir / 'latest'):
        per_class = candidate / 'per_class'
        if per_class.is_dir() and any(p.suffix.lower() in IMAGE_SUFFIXES for p in per_class.iterdir() if p.is_file()):
            return candidate
    return None


def _canonicalize_images(images: torch.Tensor) -> torch.Tensor:
    images = torch.as_tensor(images).detach().cpu().float()

    # Accept a variety of legacy shapes and normalize to [N, 3, H, W].
    if images.ndim == 2:  # [H, W]
        images = images.unsqueeze(0).unsqueeze(0)
    elif images.ndim == 3:
        if images.shape[0] in (1, 3):  # [C, H, W]
            images = images.unsqueeze(0)
        elif images.shape[-1] in (1, 3):  # [H, W, C]
            images = images.permute(2, 0, 1).unsqueeze(0)
        else:  # [N, H, W]
            images = images.unsqueeze(1)
    elif images.ndim == 4:
        if images.shape[1] in (1, 3):  # [N, C, H, W]
            pass
        elif images.shape[-1] in (1, 3):  # [N, H, W, C]
            images = images.permute(0, 3, 1, 2)
        else:
            raise ValueError(f'Unsupported 4D distilled replay tensor shape: {tuple(images.shape)}')
    else:
        raise ValueError(f'Unsupported distilled replay tensor rank: {images.ndim}')

    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    elif images.shape[1] != 3:
        raise ValueError(f'Expected 1 or 3 channels, got shape {tuple(images.shape)}')

    return images.contiguous()


def _canonicalize_labels(labels: torch.Tensor, num_images: int) -> torch.Tensor:
    labels = torch.as_tensor(labels).detach().cpu().long().view(-1)
    if labels.numel() == 1 and num_images > 1:
        labels = labels.repeat(num_images)
    if labels.numel() != num_images:
        raise ValueError(f'Label count {labels.numel()} does not match number of images {num_images}')
    return labels


def _load_tensor_bundle(bundle_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        payload = torch.load(bundle_path, map_location='cpu', weights_only=True)
    except TypeError:  # torch < 2.0
        payload = torch.load(bundle_path, map_location='cpu')
    if not isinstance(payload, dict) or 'images' not in payload or 'labels' not in payload:
        raise ValueError(f'{bundle_path} must contain an images/labels dictionary')
    images = _canonicalize_images(payload['images'])
    labels = _canonicalize_labels(payload['labels'], images.shape[0])
    return images, labels


def _read_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _load_image_export(export_dir: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    per_class_dir = export_dir / 'per_class'
    image_paths = sorted(
        path for path in per_class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f'No replay images found in {per_class_dir}')

    manifest_labels = None
    manifest_path = export_dir / 'manifest.json'
    if manifest_path.exists():
        with manifest_path.open('r', encoding='utf-8') as handle:
            manifest = json.load(handle)
        if isinstance(manifest.get('labels'), list) and len(manifest['labels']) == len(image_paths):
            manifest_labels = [int(label) for label in manifest['labels']]

    images = []
    labels = []
    for index, path in enumerate(image_paths):
        match = CLASS_PATTERN.search(path.stem)
        if match is not None:
            label = int(match.group(1))
        elif manifest_labels is not None:
            label = manifest_labels[index]
        else:
            raise ValueError(
                f'Cannot infer the label for {path}. Use class_XXX filenames or provide manifest.json labels.'
            )
        images.append(_read_rgb_tensor(path))
        labels.append(label)

    target_hw = tuple(images[0].shape[-2:])
    normalized = []
    for image in images:
        if tuple(image.shape[-2:]) != target_hw:
            image = F.interpolate(image.unsqueeze(0), size=target_hw, mode='bilinear', align_corners=False).squeeze(0)
        normalized.append(image)
    return torch.stack(normalized), torch.tensor(labels, dtype=torch.long)


def _load_task_export(task_dir: Path, source: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[Path]]:
    source = str(source).lower().replace('-', '_')
    if source not in {'images', 'bundle', 'auto'}:
        raise ValueError(f'Unknown distilled replay source {source!r}; expected images, bundle, or auto')

    if source in {'images', 'auto'}:
        export_dir = _find_image_export(task_dir)
        if export_dir is not None:
            images, labels = _load_image_export(export_dir)
            return images, labels, export_dir / 'per_class'
        if source == 'images':
            return None, None, None

    bundle_path = _find_bundle(task_dir)
    if bundle_path is None:
        return None, None, None
    images, labels = _load_tensor_bundle(bundle_path)
    return images, labels, bundle_path


def load_distilled_replay(
    base_dir: Path,
    upto_task_exclusive: int,
    task_sizes: Sequence[int],
    return_task_ids: bool = False,
    source: str = 'auto',
    strict: bool = False,
    label_mode: str = 'local',
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], List[Path]]:
    """Load all completed old-task replay exports below ``base_dir``.

    ``source='images'`` reads the generated PNGs directly. ``label_mode`` is
    ``local`` for the project's native per-task labels and ``global`` for
    externally prepared exports whose filenames already use global class IDs.
    """

    base_dir = Path(base_dir)
    label_mode = str(label_mode).lower()
    if label_mode not in {'local', 'global'}:
        raise ValueError(f'Unknown label_mode {label_mode!r}; expected local or global')
    if upto_task_exclusive > len(task_sizes):
        raise ValueError('task_sizes does not cover every requested replay task')

    images_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    task_id_list: List[torch.Tensor] = []
    used_paths: List[Path] = []
    missing_tasks: List[Path] = []

    class_offset = 0
    target_hw: Optional[Tuple[int, int]] = None
    for task_id in range(upto_task_exclusive):
        task_dir = base_dir / f'task_{task_id:02d}'
        images, labels, used_path = _load_task_export(task_dir, source=source)
        if images is None or labels is None:
            missing_tasks.append(task_dir)
            class_offset += int(task_sizes[task_id])
            continue

        labels = _canonicalize_labels(labels, images.shape[0])
        task_size = int(task_sizes[task_id])
        if label_mode == 'local':
            if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= task_size):
                raise ValueError(
                    f'{used_path} has local labels outside [0, {task_size - 1}]: '
                    f'[{int(labels.min())}, {int(labels.max())}]'
                )
            labels = labels + int(class_offset)
        elif labels.numel() and (int(labels.min()) < class_offset or int(labels.max()) >= class_offset + task_size):
            raise ValueError(
                f'{used_path} has global labels outside task {task_id} range '
                f'[{class_offset}, {class_offset + task_size - 1}]'
            )

        if target_hw is None:
            target_hw = tuple(images.shape[-2:])
        elif tuple(images.shape[-2:]) != target_hw:
            images = F.interpolate(images, size=target_hw, mode='bilinear', align_corners=False)

        images_list.append(images)
        labels_list.append(labels)
        task_id_list.append(torch.full((images.shape[0],), int(task_id), dtype=torch.long))
        used_paths.append(used_path)
        class_offset += task_size

    if strict and missing_tasks:
        missing = ', '.join(str(path) for path in missing_tasks)
        raise FileNotFoundError(
            f'Missing distilled replay exports for {len(missing_tasks)} task(s): {missing}. '
            f'Expected source={source!r} below {base_dir}.'
        )

    if not images_list:
        if return_task_ids:
            return None, None, None, used_paths
        return None, None, used_paths

    images = torch.cat(images_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    task_ids = torch.cat(task_id_list, dim=0) if task_id_list else None
    if return_task_ids:
        return images, labels, task_ids, used_paths
    return images, labels, used_paths
