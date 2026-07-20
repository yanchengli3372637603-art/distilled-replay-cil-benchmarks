import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from utils.distilled_replay import load_distilled_replay, resolve_distilled_replay_root


def _write_task(root: Path, task_id: int, labels):
    export = root / f'task_{task_id:02d}'
    per_class = export / 'per_class'
    per_class.mkdir(parents=True)
    for index, label in enumerate(labels):
        pixels = np.full((8, 8, 3), fill_value=label * 20 + index, dtype=np.uint8)
        Image.fromarray(pixels).save(per_class / f'class_{label:03d}_ipc{index}.png')
    (export / 'manifest.json').write_text(
        json.dumps({'num_images': len(labels), 'labels': list(labels)}), encoding='utf-8'
    )


def test_reads_png_exports_and_offsets_local_labels(tmp_path):
    root = tmp_path / 'seed_1993'
    _write_task(root, 0, [0, 1])
    _write_task(root, 1, [0, 1])

    images, labels, task_ids, paths = load_distilled_replay(
        root, 2, [2, 2], return_task_ids=True, source='images', strict=True
    )

    assert tuple(images.shape) == (4, 3, 8, 8)
    assert labels.tolist() == [0, 1, 2, 3]
    assert task_ids.tolist() == [0, 0, 1, 1]
    assert all(path.name == 'per_class' for path in paths)
    assert torch.all((images >= 0) & (images <= 1))


def test_strict_mode_rejects_missing_task(tmp_path):
    _write_task(tmp_path, 0, [0])
    with pytest.raises(FileNotFoundError, match='task_01'):
        load_distilled_replay(tmp_path, 2, [1, 1], source='images', strict=True)


def test_resolves_seed_parent(tmp_path):
    root = tmp_path / 'lgm_official' / 'seed_7'
    _write_task(root, 0, [0])
    assert resolve_distilled_replay_root(str(tmp_path), seed=7) == root.resolve()
