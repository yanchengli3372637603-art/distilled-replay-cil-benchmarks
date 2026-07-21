#!/usr/bin/env python3
"""Run pinned official Mammoth with either its real buffer or distilled PNGs."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from official_benchmark.distilled_buffer import (
    DistilledImageCatalog,
    install_distilled_buffer,
    parse_task_sizes,
)


MAMMOTH_COMMIT = 'e75a491c69fd729edeb01431afb753d9157d9a81'


def _split_arguments(argv: Sequence[str]):
    if '--' not in argv:
        raise SystemExit(
            'Separate adapter arguments from official Mammoth arguments with --'
        )
    separator = list(argv).index('--')
    return list(argv[:separator]), list(argv[separator + 1:])


def _get_option(arguments: Sequence[str], name: str) -> str | None:
    variants = {name, name.replace('_', '-')}
    for index, argument in enumerate(arguments):
        key, equals, value = argument.partition('=')
        if key in variants:
            if equals:
                return value
            if index + 1 >= len(arguments):
                raise ValueError(f'Missing value for {argument}')
            return arguments[index + 1]
    return None


def _has_option(arguments: Sequence[str], name: str) -> bool:
    variants = {name, name.replace('_', '-')}
    return any(argument.partition('=')[0] in variants for argument in arguments)


def _load_order_file(path: str, class_count: int) -> List[int]:
    text = Path(path).expanduser().read_text(encoding='utf-8').strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [part.strip() for part in text.replace('\n', ',').split(',') if part.strip()]
    if isinstance(payload, dict):
        payload = payload.get('class_order')
    if not isinstance(payload, list):
        raise ValueError('class-order file must contain a JSON list or comma-separated integers')
    order = [int(value) for value in payload]
    if sorted(order) != list(range(class_count)):
        raise ValueError(
            f'class-order file must be a permutation of 0..{class_count - 1}'
        )
    return order


def _mammoth_label_map(
    mode: str,
    seed: int,
    class_count: int,
    order_file: str | None,
) -> List[int] | None:
    """Return original-class -> incremental-label mapping used by Mammoth.

    The generator stores ``class_order[k] = original class for incremental
    label k``. Mammoth expects the inverse mapping when it rewrites targets.
    """

    if mode == 'sequential':
        return None
    if mode == 'file':
        if not order_file:
            raise ValueError('--generator-class-order-file is required for file mode')
        generator_order = _load_order_file(order_file, class_count)
    else:
        generator_order = np.random.RandomState(seed).permutation(class_count).tolist()
    inverse = [0] * class_count
    for incremental_label, original_class in enumerate(generator_order):
        inverse[int(original_class)] = int(incremental_label)
    return inverse


def _verify_mammoth_checkout(mammoth_root: Path) -> None:
    if not (mammoth_root / 'main.py').is_file():
        raise FileNotFoundError(
            f'Missing Mammoth submodule at {mammoth_root}. Run: '
            f'git submodule update --init --recursive'
        )
    try:
        actual = subprocess.check_output(
            ['git', '-C', str(mammoth_root), 'rev-parse', 'HEAD'],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f'Cannot verify pinned Mammoth checkout: {exc}') from exc
    if actual != MAMMOTH_COMMIT:
        raise RuntimeError(
            f'Mammoth checkout is {actual}, expected pinned commit {MAMMOTH_COMMIT}'
        )


def _write_real_audit(path: str | None, status: str, payload: dict) -> None:
    if not path:
        return
    audit_path = Path(path).expanduser().resolve()
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps({'status': status, **payload}, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def parse_adapter_args(argv: Sequence[str]):
    adapter_argv, mammoth_argv = _split_arguments(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-source', required=True, choices=['real', 'distilled'])
    parser.add_argument('--distilled-root')
    parser.add_argument('--task-sizes', required=True,
                        help='Comma-separated class counts, one for each generated task.')
    parser.add_argument('--distilled-label-mode', default='local', choices=['local', 'global'])
    parser.add_argument('--generator-class-order', default='seeded',
                        choices=['seeded', 'sequential', 'file'])
    parser.add_argument('--generator-class-order-file')
    parser.add_argument('--audit-file')
    return parser.parse_args(adapter_argv), mammoth_argv


def main(argv: Sequence[str] | None = None):
    adapter, mammoth_argv = parse_adapter_args(sys.argv[1:] if argv is None else argv)
    repo_root = Path(__file__).resolve().parents[1]
    mammoth_root = repo_root / 'third_party' / 'mammoth'
    _verify_mammoth_checkout(mammoth_root)

    model_name = _get_option(mammoth_argv, '--model')
    dataset = _get_option(mammoth_argv, '--dataset')
    seed_text = _get_option(mammoth_argv, '--seed')
    if not model_name or not dataset or seed_text is None:
        raise ValueError('Official Mammoth arguments must include --model, --dataset, and --seed')
    seed = int(seed_text)
    task_sizes = parse_task_sizes(adapter.task_sizes)
    model_file = mammoth_root / 'models' / f"{model_name.replace('-', '_')}.py"
    if not model_file.is_file():
        raise FileNotFoundError(f'Cannot locate official Mammoth method file: {model_file}')
    model_sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()

    if _has_option(mammoth_argv, '--permute_classes') or _has_option(mammoth_argv, '--custom_class_order'):
        raise ValueError(
            'Do not pass Mammoth class-order options directly; use '
            '--generator-class-order so both sides of the pair stay identical.'
        )
    class_map = _mammoth_label_map(
        adapter.generator_class_order,
        seed,
        sum(task_sizes),
        adapter.generator_class_order_file,
    )
    if class_map is None:
        mammoth_argv.extend(['--permute_classes', '0'])
    else:
        mammoth_argv.extend([
            '--permute_classes', '1',
            '--custom_class_order', ','.join(str(value) for value in class_map),
        ])

    common_audit = {
        'replay_source': adapter.replay_source,
        'official_mammoth_commit': MAMMOTH_COMMIT,
        'official_model_file_untouched': True,
        'official_model_file': str(model_file.resolve()),
        'official_model_file_sha256': model_sha256,
        'model': model_name,
        'dataset': dataset,
        'seed': seed,
        'task_sizes': task_sizes,
        'generator_class_order': adapter.generator_class_order,
        'mammoth_original_to_incremental_label': class_map,
        'mammoth_arguments': mammoth_argv,
    }

    sys.path.insert(0, str(mammoth_root))
    os.chdir(mammoth_root)
    catalog = None
    status = 'failed'
    if adapter.replay_source == 'distilled':
        catalog = DistilledImageCatalog(
            configured_root=adapter.distilled_root,
            seed=seed,
            dataset=dataset,
            task_sizes=task_sizes,
            label_mode=adapter.distilled_label_mode,
            audit_file=adapter.audit_file,
        )
        install_distilled_buffer(catalog, model_name=model_name)

    old_argv = sys.argv
    try:
        sys.argv = [str(mammoth_root / 'main.py'), *mammoth_argv]
        mammoth_main = importlib.import_module('main')
        mammoth_main.main()
        status = 'complete'
    finally:
        sys.argv = old_argv
        if catalog is not None:
            catalog.write_audit(status, common_audit)
        else:
            _write_real_audit(adapter.audit_file, status, common_audit)


if __name__ == '__main__':
    main()
