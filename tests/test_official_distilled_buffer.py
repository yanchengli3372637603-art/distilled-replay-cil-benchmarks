import json
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from official_benchmark.distilled_buffer import (
    DistilledImageCatalog,
    install_distilled_buffer,
)


def _write_exports(root, task_sizes):
    for task_id, task_size in enumerate(task_sizes):
        per_class = root / f'task_{task_id:02d}' / 'per_class'
        per_class.mkdir(parents=True)
        for label in range(task_size):
            pixels = np.full((12, 9, 3), 30 + task_id * 50 + label * 20, dtype=np.uint8)
            Image.fromarray(pixels).save(per_class / f'class_{label:03d}_ipc0.png')


def test_catalog_strictly_reads_and_offsets_generated_pngs(tmp_path):
    _write_exports(tmp_path, [2, 2])
    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[2, 2]
    )

    examples = torch.zeros(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    replaced = catalog.replace_examples(examples, labels)

    assert replaced.shape == examples.shape
    assert replaced.dtype == examples.dtype
    assert torch.all(replaced.flatten(1).sum(1) > 0)
    assert catalog.num_images == 4
    assert catalog.global_to_task_local(0) == (0, 0)
    assert catalog.global_to_task_local(1) == (0, 1)
    assert catalog.global_to_task_local(2) == (1, 0)
    assert catalog.global_to_task_local(3) == (1, 1)
    assert 'task_00' in str(catalog.paths_by_task_local[(0, 0)][0])
    assert 'task_01' in str(catalog.paths_by_task_local[(1, 0)][0])


def test_class_filenames_override_stale_manifest_for_local_labels(tmp_path):
    _write_exports(tmp_path, [1])
    per_class = tmp_path / 'task_00' / 'per_class'
    Image.fromarray(np.full((8, 8, 3), 77, dtype=np.uint8)).save(
        per_class / 'class_000_ipc1.png'
    )
    (tmp_path / 'task_00' / 'manifest.json').write_text(
        json.dumps({'labels': [0], 'label_space': 'task_local'}),
        encoding='utf-8',
    )

    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[1]
    )

    assert catalog.num_images == 2
    assert len(catalog.paths_by_task_local[(0, 0)]) == 2


def test_audit_records_explicit_global_to_local_mapping(tmp_path):
    _write_exports(tmp_path, [2, 3])
    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[2, 3]
    )

    audit = catalog.audit_payload('complete')
    assert audit['label_mode_on_disk'] == 'local'
    assert audit['buffer_label_mode'] == 'global_incremental'
    assert audit['label_mapping'] == [
        {'task_id': 0, 'global_offset': 0, 'global_range': [0, 1], 'local_range': [0, 1]},
        {'task_id': 1, 'global_offset': 2, 'global_range': [2, 4], 'local_range': [0, 2]},
    ]


def test_catalog_fails_before_training_when_a_task_is_missing(tmp_path):
    _write_exports(tmp_path, [2])
    with pytest.raises(FileNotFoundError, match='task_01'):
        DistilledImageCatalog(
            str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[2, 2]
        )


def test_official_buffer_patch_changes_only_examples(monkeypatch, tmp_path):
    _write_exports(tmp_path, [2])
    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[2]
    )

    class OfficialBuffer:
        def __init__(self, *args, **kwargs):
            self.received = None

        def add_data(self, examples, labels=None, **kwargs):
            self.received = (examples.clone(), labels.clone(), kwargs)

    utils_module = types.ModuleType('utils')
    utils_module.__path__ = []
    buffer_module = types.ModuleType('utils.buffer')
    buffer_module.Buffer = OfficialBuffer
    utils_module.buffer = buffer_module
    monkeypatch.setitem(sys.modules, 'utils', utils_module)
    monkeypatch.setitem(sys.modules, 'utils.buffer', buffer_module)

    original, patched = install_distilled_buffer(catalog, 'er_ace')
    assert original is OfficialBuffer
    assert buffer_module.Buffer is patched

    buffer = patched(20)
    real_examples = torch.zeros(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    buffer.add_data(examples=real_examples, labels=labels)
    stored_examples, stored_labels, stored_extra = buffer.received

    assert not torch.equal(stored_examples, real_examples)
    assert torch.equal(stored_labels, labels)
    assert stored_extra == {}


def test_patch_rejects_image_dependent_buffer_metadata(monkeypatch, tmp_path):
    _write_exports(tmp_path, [1])
    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[1]
    )

    class OfficialBuffer:
        def add_data(self, *args, **kwargs):
            raise AssertionError('must reject before calling official buffer')

    utils_module = types.ModuleType('utils')
    utils_module.__path__ = []
    buffer_module = types.ModuleType('utils.buffer')
    buffer_module.Buffer = OfficialBuffer
    utils_module.buffer = buffer_module
    monkeypatch.setitem(sys.modules, 'utils', utils_module)
    monkeypatch.setitem(sys.modules, 'utils.buffer', buffer_module)

    _, patched = install_distilled_buffer(catalog, 'er')
    with pytest.raises(RuntimeError, match='image-dependent'):
        patched().add_data(
            examples=torch.zeros(1, 3, 8, 8),
            labels=torch.tensor([0]),
            logits=torch.zeros(1, 2),
        )


def test_patch_rejects_derpp_instead_of_claiming_a_source_only_pair(tmp_path):
    _write_exports(tmp_path, [1])
    catalog = DistilledImageCatalog(
        str(tmp_path), seed=7, dataset='seq-cifar100', task_sizes=[1]
    )
    with pytest.raises(ValueError, match=r'DER\+\+ logits'):
        install_distilled_buffer(catalog, 'derpp')
