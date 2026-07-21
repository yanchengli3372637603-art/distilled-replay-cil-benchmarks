#!/usr/bin/env python3
"""Run official Mammoth real-buffer vs distilled-buffer paired experiments."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from official_benchmark.distilled_buffer import DistilledImageCatalog, parse_task_sizes


METHOD_ARGUMENTS = {
    # The method implementation itself comes from the pinned Mammoth
    # submodule. These are experiment hyperparameters, applied identically to
    # the real and distilled run of each pair.
    'er': ['--lr', '0.1'],
    'er_ace': [
        '--lr', '0.1',
        '--task_free', '0',
        '--use_custom_classifier', '1',
    ],
    'er_ace_lider': [
        '--lr', '0.1',
        '--dataset_config', 'lider',
        '--alpha_lip_lambda', '0.1',
        '--beta_lip_lambda', '0.3',
    ],
}

FLOAT = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
ACCURACY_PATTERN = re.compile(
    rf"'accmean_task(\d+)':\s*(?:np\.float(?:32|64)\()?({FLOAT})"
)
FORGETTING_PATTERN = re.compile(
    rf"'forgetting':\s*(?:np\.float(?:32|64)\()?({FLOAT})"
)


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distilled-root', required=True,
                        help='Generated path containing task_XX or seed_{seed}/task_XX.')
    parser.add_argument('--data-root', required=True,
                        help='Mammoth dataset/cache directory. CIFAR is downloaded here if absent.')
    parser.add_argument('--output-dir', default='official_benchmark_outputs')
    parser.add_argument('--dataset', default='seq-cifar100', choices=['seq-cifar100'],
                        help='The first validated benchmark matches this project\'s CIFAR-100 exports.')
    parser.add_argument('--task-sizes', default=','.join(['10'] * 10))
    parser.add_argument('--methods', nargs='+', default=list(METHOD_ARGUMENTS),
                        choices=sorted(METHOD_ARGUMENTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[1993, 1996, 1997])
    parser.add_argument('--buffer-size', type=int, default=500)
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--n-epochs', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--generator-class-order', default='seeded',
                        choices=['seeded', 'sequential', 'file'])
    parser.add_argument('--generator-class-order-file')
    parser.add_argument('--distilled-label-mode', default='local', choices=['local', 'global'])
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--resume', action='store_true',
                        help='Reuse a completed run.json instead of running that pair again.')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def parse_mammoth_log(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Mammoth did not produce its result log: {path}')
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(
            f'Expected exactly one run in {path}, found {len(lines)}. '
            f'Use a new --output-dir or --resume.'
        )
    line = lines[0]
    accuracy_pairs = [(int(task), float(value)) for task, value in ACCURACY_PATTERN.findall(line)]
    if not accuracy_pairs:
        raise ValueError(f'Cannot find accmean_task* values in {path}')
    accuracy_pairs.sort()
    expected = list(range(1, len(accuracy_pairs) + 1))
    actual = [task for task, _ in accuracy_pairs]
    if actual != expected:
        raise ValueError(f'Non-contiguous task accuracy fields in {path}: {actual}')
    curve = [value for _, value in accuracy_pairs]
    forgetting_match = FORGETTING_PATTERN.search(line)
    return {
        'task_accuracy': curve,
        'last_accuracy': curve[-1],
        'average_accuracy': statistics.fmean(curve),
        'forgetting': float(forgetting_match.group(1)) if forgetting_match else None,
        'mammoth_log': str(path.resolve()),
    }


def _metric(values: List[float]) -> dict:
    return {
        'mean': statistics.fmean(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def aggregate(runs: List[dict]):
    groups = []
    for method in sorted({run['method'] for run in runs}):
        for source in ('original', 'distilled'):
            selected = [run for run in runs if run['method'] == method and run['source'] == source]
            if not selected:
                continue
            last = _metric([run['last_accuracy'] for run in selected])
            average = _metric([run['average_accuracy'] for run in selected])
            groups.append({
                'method': method,
                'source': source,
                'seeds': len(selected),
                'last_accuracy_mean': last['mean'],
                'last_accuracy_std': last['std'],
                'average_accuracy_mean': average['mean'],
                'average_accuracy_std': average['std'],
            })

    deltas = []
    for method in sorted({run['method'] for run in runs}):
        original = {
            run['seed']: run for run in runs
            if run['method'] == method and run['source'] == 'original'
        }
        distilled = {
            run['seed']: run for run in runs
            if run['method'] == method and run['source'] == 'distilled'
        }
        if set(original) != set(distilled):
            raise RuntimeError(
                f'Unpaired results for {method}: original={sorted(original)}, '
                f'distilled={sorted(distilled)}'
            )
        seed_deltas = []
        for seed in sorted(original):
            seed_deltas.append({
                'method': method,
                'seed': seed,
                'last_accuracy_delta': (
                    distilled[seed]['last_accuracy'] - original[seed]['last_accuracy']
                ),
                'average_accuracy_delta': (
                    distilled[seed]['average_accuracy'] - original[seed]['average_accuracy']
                ),
            })
        last = _metric([row['last_accuracy_delta'] for row in seed_deltas])
        average = _metric([row['average_accuracy_delta'] for row in seed_deltas])
        deltas.append({
            'method': method,
            'paired_seeds': len(seed_deltas),
            'last_accuracy_delta_mean': last['mean'],
            'last_accuracy_delta_std': last['std'],
            'average_accuracy_delta_mean': average['mean'],
            'average_accuracy_delta_std': average['std'],
            'per_seed': seed_deltas,
        })
    return groups, deltas


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    flat_rows = [{key: value for key, value in row.items() if key != 'per_seed'} for row in rows]
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)


def write_markdown(path: Path, groups: List[dict], deltas: List[dict]) -> None:
    lines = [
        '# Official Mammoth replay comparison',
        '',
        'The only paired-run difference is the image tensor written to the official replay buffer.',
        '',
        '| Method | Replay data | Seeds | Last accuracy | Average incremental accuracy |',
        '|---|---|---:|---:|---:|',
    ]
    for row in groups:
        lines.append(
            f"| {row['method']} | {row['source']} | {row['seeds']} | "
            f"{row['last_accuracy_mean']:.2f} ± {row['last_accuracy_std']:.2f} | "
            f"{row['average_accuracy_mean']:.2f} ± {row['average_accuracy_std']:.2f} |"
        )
    lines.extend([
        '',
        'Positive deltas mean distilled replay is better. Deltas are computed within seed first.',
        '',
        '| Method | Paired seeds | Δ last accuracy | Δ average incremental accuracy |',
        '|---|---:|---:|---:|',
    ])
    for row in deltas:
        lines.append(
            f"| {row['method']} | {row['paired_seeds']} | "
            f"{row['last_accuracy_delta_mean']:+.2f} ± {row['last_accuracy_delta_std']:.2f} | "
            f"{row['average_accuracy_delta_mean']:+.2f} ± "
            f"{row['average_accuracy_delta_std']:.2f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_command(args, repo_root: Path, method: str, source: str, seed: int, run_dir: Path):
    audit_file = run_dir / 'replay_audit.json'
    result_root = run_dir / 'mammoth_results'
    command = [
        args.python,
        str(repo_root / 'official_benchmark' / 'run_mammoth.py'),
        '--replay-source', 'real' if source == 'original' else 'distilled',
        '--task-sizes', args.task_sizes,
        '--distilled-label-mode', args.distilled_label_mode,
        '--generator-class-order', args.generator_class_order,
        '--audit-file', str(audit_file),
    ]
    if source == 'distilled':
        command.extend(['--distilled-root', args.distilled_root])
    if args.generator_class_order_file:
        command.extend(['--generator-class-order-file', args.generator_class_order_file])

    command.extend([
        '--',
        '--model', method,
        '--dataset', args.dataset,
        '--buffer_size', str(args.buffer_size),
        '--seed', str(seed),
        '--device', args.device,
        '--base_path', str(Path(args.data_root).expanduser().resolve()),
        '--results_path', str(result_root.resolve()),
        '--enable_other_metrics', '1',
        '--non_verbose', '1',
        '--disable_log', '0',
        '--notes', f'replay_source={source}',
        *METHOD_ARGUMENTS[method],
    ])
    if args.batch_size is not None:
        command.extend(['--batch_size', str(args.batch_size)])
    if args.n_epochs is not None:
        command.extend(['--n_epochs', str(args.n_epochs)])
    if args.num_workers is not None:
        command.extend(['--num_workers', str(args.num_workers)])
    return command, result_root, audit_file


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (repo_root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate every seed before launching even the first expensive original
    # run. Missing, mislabeled, or corrupt distilled images fail here.
    task_sizes = parse_task_sizes(args.task_sizes)
    for seed in args.seeds:
        catalog = DistilledImageCatalog(
            configured_root=args.distilled_root,
            seed=seed,
            dataset=args.dataset,
            task_sizes=task_sizes,
            label_mode=args.distilled_label_mode,
        )
        print(
            f'Validated distilled replay seed={seed}: '
            f'{catalog.num_images} PNGs from {catalog.root}',
            flush=True,
        )

    runs = []
    for method in args.methods:
        for seed in args.seeds:
            for source in ('original', 'distilled'):
                run_dir = output_dir / 'runs' / method / f'seed_{seed}' / source
                run_json = run_dir / 'run.json'
                if run_json.is_file():
                    if not args.resume:
                        raise FileExistsError(
                            f'{run_json} already exists. Use --resume or a new --output-dir.'
                        )
                    runs.append(json.loads(run_json.read_text(encoding='utf-8')))
                    continue

                command, result_root, audit_file = build_command(
                    args, repo_root, method, source, seed, run_dir
                )
                print(shlex.join(command), flush=True)
                if args.dry_run:
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(command, cwd=repo_root, check=True)

                mammoth_log = result_root / 'class-il' / args.dataset / method / 'logs.pyd'
                metrics = parse_mammoth_log(mammoth_log)
                audit = json.loads(audit_file.read_text(encoding='utf-8'))
                if audit.get('status') != 'complete':
                    raise RuntimeError(f'Incomplete replay audit: {audit_file}')
                if source == 'distilled' and not audit.get('direct_png_read'):
                    raise RuntimeError(f'Distilled run did not audit direct PNG reads: {audit_file}')
                run = {
                    'method': method,
                    'source': source,
                    'seed': seed,
                    'dataset': args.dataset,
                    'buffer_size': args.buffer_size,
                    **metrics,
                    'audit_file': str(audit_file.resolve()),
                    'command': command,
                }
                write_json(run_json, run)
                runs.append(run)

    if args.dry_run:
        return

    groups, deltas = aggregate(runs)
    write_json(output_dir / 'summary.json', {
        'definition': 'distilled minus original, paired within method and seed',
        'groups': groups,
        'paired_deltas': deltas,
        'runs': runs,
    })
    write_csv(output_dir / 'summary.csv', groups)
    write_csv(output_dir / 'paired_deltas.csv', deltas)
    write_markdown(output_dir / 'RESULTS.md', groups, deltas)
    print(f'Paired comparison: {output_dir / "RESULTS.md"}')


if __name__ == '__main__':
    main()
