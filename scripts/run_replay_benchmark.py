#!/usr/bin/env python3
"""Run paired real-vs-distilled replay experiments and aggregate deltas."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


DEFAULT_ALGORITHMS = ['er', 'er_ace', 'derpp', 'clser']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='exps/cifar10.json', help='Base experiment JSON.')
    parser.add_argument('--distilled-root', required=True,
                        help='Path containing task_XX, seed_{seed}/task_XX, or lgm_official/seed_{seed}/task_XX.')
    parser.add_argument('--algorithms', nargs='+', default=DEFAULT_ALGORITHMS,
                        choices=['er', 'er_ace', 'derpp', 'clser', 'macil'])
    parser.add_argument('--sources', nargs='+', default=['real', 'distilled'], choices=['real', 'distilled'])
    parser.add_argument('--seed', nargs='+', type=int, help='Override seed list from the base config.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--lora-type', default='elora', choices=['elora', 'hlora', 'glora'])
    parser.add_argument('--real-replay-ipc', type=int, default=1)
    parser.add_argument('--replay-batch-size', type=int, default=4)
    parser.add_argument('--output-dir', default='benchmark_outputs')
    parser.add_argument('--python', default=sys.executable, help='Python executable used to launch training.')
    parser.add_argument('--skip-no-replay', action='store_true', help='Do not run the no-replay reference.')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without launching training.')
    return parser.parse_args()


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_runs(path: Path):
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    return payload['runs']


def metric_summary(values):
    return {
        'mean': statistics.fmean(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def aggregate(all_runs):
    grouped = {}
    for run in all_runs:
        key = (run['algorithm'], run['replay_source'])
        grouped.setdefault(key, []).append(run)

    rows = []
    for (algorithm, source), runs in sorted(grouped.items()):
        last = metric_summary([float(run['last_accuracy']) for run in runs])
        average = metric_summary([float(run['average_accuracy']) for run in runs])
        forgetting_values = [float(run['forgetting']) for run in runs if run['forgetting'] is not None]
        forgetting = metric_summary(forgetting_values) if forgetting_values else {'mean': None, 'std': None}
        rows.append({
            'algorithm': algorithm,
            'source': source,
            'seeds': len(runs),
            'last_accuracy_mean': last['mean'],
            'last_accuracy_std': last['std'],
            'average_accuracy_mean': average['mean'],
            'average_accuracy_std': average['std'],
            'forgetting_mean': forgetting['mean'],
            'forgetting_std': forgetting['std'],
        })

    deltas = []
    algorithms = sorted({algorithm for algorithm, _ in grouped})
    for algorithm in algorithms:
        real = {run['seed']: run for run in grouped.get((algorithm, 'real'), [])}
        distilled = {run['seed']: run for run in grouped.get((algorithm, 'distilled'), [])}
        shared_seeds = sorted(set(real) & set(distilled))
        if not shared_seeds:
            continue
        last_delta = [distilled[seed]['last_accuracy'] - real[seed]['last_accuracy'] for seed in shared_seeds]
        average_delta = [distilled[seed]['average_accuracy'] - real[seed]['average_accuracy'] for seed in shared_seeds]
        last = metric_summary(last_delta)
        average = metric_summary(average_delta)
        deltas.append({
            'algorithm': algorithm,
            'paired_seeds': len(shared_seeds),
            'last_accuracy_delta_mean': last['mean'],
            'last_accuracy_delta_std': last['std'],
            'average_accuracy_delta_mean': average['mean'],
            'average_accuracy_delta_std': average['std'],
        })
    return rows, deltas


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows, deltas):
    lines = [
        '# Replay benchmark summary',
        '',
        'All values are percentage points. Deltas are paired as distilled minus real at the same seed.',
        '',
        '| Algorithm | Source | Seeds | Last acc. | Avg. acc. | Forgetting |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        forgetting = 'n/a' if row['forgetting_mean'] is None else f"{row['forgetting_mean']:.2f} ± {row['forgetting_std']:.2f}"
        lines.append(
            f"| {row['algorithm']} | {row['source']} | {row['seeds']} | "
            f"{row['last_accuracy_mean']:.2f} ± {row['last_accuracy_std']:.2f} | "
            f"{row['average_accuracy_mean']:.2f} ± {row['average_accuracy_std']:.2f} | {forgetting} |"
        )
    lines.extend([
        '',
        '| Algorithm | Paired seeds | Δ last acc. | Δ avg. acc. |',
        '|---|---:|---:|---:|',
    ])
    for row in deltas:
        lines.append(
            f"| {row['algorithm']} | {row['paired_seeds']} | "
            f"{row['last_accuracy_delta_mean']:+.2f} ± {row['last_accuracy_delta_std']:.2f} | "
            f"{row['average_accuracy_delta_mean']:+.2f} ± {row['average_accuracy_delta_std']:.2f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    raise SystemExit(
        'This legacy script adapts replay losses inside MACIL and is not a '
        'source-only comparison of official methods. Use '
        'official_benchmark/run_paired_benchmark.py instead.'
    )

    # Kept below only to make old result files auditable; this path is
    # intentionally unreachable for new experiments.
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_path = (repo_root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    output_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with config_path.open('r', encoding='utf-8') as handle:
        base_config = json.load(handle)
    base_config.update({
        'enable_official_lgm': False,
        'enable_official_lgm_refresh': False,
        'enable_official_lgm_linear_eval': False,
        'distilled_guidance_enable': False,
        'enable_replay': True,
        'distilled_replay_strict': True,
        'distilled_replay_source': 'images',
        'real_replay_ipc': args.real_replay_ipc,
        'replay_batch_size': args.replay_batch_size,
    })
    if args.seed:
        base_config['seed'] = args.seed
    resolved_config = output_dir / 'resolved_benchmark_config.json'
    write_json(resolved_config, base_config)

    matrix = [] if args.skip_no_replay else [('none', 'none')]
    matrix.extend((algorithm, source) for algorithm in args.algorithms for source in args.sources)
    result_paths = []
    for algorithm, source in matrix:
        run_name = f'{algorithm}__{source}'
        result_path = output_dir / 'runs' / f'{run_name}.json'
        result_paths.append(result_path)
        command = [
            args.python,
            str(repo_root / 'main.py'),
            '--config', str(resolved_config),
            '--device', args.device,
            '--lora-type', args.lora_type,
            '--replay-algorithm', algorithm,
            '--replay-data-source', source,
            '--distilled-replay-dir', args.distilled_root,
            '--distilled-replay-source', 'images',
            '--strict-distilled-replay',
            '--real-replay-ipc', str(args.real_replay_ipc),
            '--replay-batch-size', str(args.replay_batch_size),
            '--results-file', str(result_path),
            '--output-dir', str(output_dir / 'logs'),
        ]
        if args.seed:
            command.extend(['--seed', *[str(seed) for seed in args.seed]])
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=repo_root, check=True)

    if args.dry_run:
        return

    all_runs = []
    for result_path in result_paths:
        all_runs.extend(load_runs(result_path))
    rows, deltas = aggregate(all_runs)
    write_json(output_dir / 'summary.json', {'groups': rows, 'paired_deltas': deltas, 'runs': all_runs})
    write_csv(output_dir / 'summary.csv', rows)
    write_csv(output_dir / 'paired_deltas.csv', deltas)
    write_markdown(output_dir / 'RESULTS.md', rows, deltas)
    print(f'Benchmark summary: {output_dir / "RESULTS.md"}')


if __name__ == '__main__':
    main()
