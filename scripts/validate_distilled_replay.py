#!/usr/bin/env python3
"""Validate and summarize generated distilled replay image exports."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.distilled_replay import load_distilled_replay, resolve_distilled_replay_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--task-sizes', required=True, help='Comma-separated task sizes, e.g. 10,10,10.')
    parser.add_argument('--upto-task', type=int, help='Exclusive upper task index; defaults to every listed task.')
    parser.add_argument('--seed', default='unknown')
    parser.add_argument('--dataset', default='')
    parser.add_argument('--source', choices=['images', 'bundle', 'auto'], default='images')
    parser.add_argument('--label-mode', choices=['local', 'global'], default='local')
    args = parser.parse_args()

    task_sizes = [int(value.strip()) for value in args.task_sizes.split(',') if value.strip()]
    upto_task = len(task_sizes) if args.upto_task is None else args.upto_task
    root = resolve_distilled_replay_root(args.root, seed=args.seed, dataset=args.dataset)
    images, labels, task_ids, paths = load_distilled_replay(
        root,
        upto_task_exclusive=upto_task,
        task_sizes=task_sizes,
        return_task_ids=True,
        source=args.source,
        strict=True,
        label_mode=args.label_mode,
    )
    summary = {
        'resolved_root': str(root),
        'source': args.source,
        'num_images': int(images.shape[0]),
        'image_shape': list(images.shape[1:]),
        'label_min': int(labels.min()),
        'label_max': int(labels.max()),
        'tasks': sorted(set(int(value) for value in task_ids.tolist())),
        'paths': [str(path.resolve()) for path in paths],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
