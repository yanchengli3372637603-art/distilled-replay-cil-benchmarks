#!/usr/bin/env python3
"""Strictly validate generated PNGs before an official Mammoth benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from official_benchmark.distilled_buffer import DistilledImageCatalog, parse_task_sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distilled-root', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--dataset', default='seq-cifar100')
    parser.add_argument('--task-sizes', default=','.join(['10'] * 10))
    parser.add_argument('--label-mode', default='local', choices=['local', 'global'])
    args = parser.parse_args()

    catalog = DistilledImageCatalog(
        configured_root=args.distilled_root,
        seed=args.seed,
        dataset=args.dataset,
        task_sizes=parse_task_sizes(args.task_sizes),
        label_mode=args.label_mode,
    )
    print(f'OK: {catalog.num_images} readable PNGs')
    print(f'root: {catalog.root}')
    for task_id, path in enumerate(catalog.per_class_dirs):
        offset = catalog.task_offsets[task_id]
        size = catalog.task_sizes[task_id]
        print(
            f'using: task={task_id}, local=0..{size - 1}, '
            f'global={offset}..{offset + size - 1}, path={path}'
        )


if __name__ == '__main__':
    main()

