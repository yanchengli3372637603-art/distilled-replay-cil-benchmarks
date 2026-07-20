import json
import argparse
from trainer import train

def main():
    cli = vars(setup_parser().parse_args())
    param = load_json(cli['config'])

    # Keep the historical device/LoRA CLI behavior and apply only explicit
    # replay overrides. This makes one base config reusable for every paired
    # real-vs-distilled benchmark run.
    param['device'] = cli['device']
    param['lora_type'] = cli['lora_type']
    override_keys = (
        'replay_algorithm',
        'replay_data_source',
        'distilled_replay_dir',
        'distilled_replay_source',
        'distilled_replay_strict',
        'real_replay_ipc',
        'replay_batch_size',
        'enable_replay',
        'results_file',
        'output_dir',
    )
    for key in override_keys:
        if cli.get(key) is not None:
            param[key] = cli[key]
    if cli.get('seed') is not None:
        param['seed'] = cli['seed']
    train(param)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)

    return param


def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/finetune.json',
                        help='Json file of settings.')
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--lora_type', '--lora-type', dest='lora_type', type=str, default='elora', choices=['glora', 'hlora', 'elora'])
    parser.add_argument('--replay-algorithm', choices=['none', 'er', 'er_ace', 'derpp', 'clser', 'macil'])
    parser.add_argument('--replay-data-source', choices=['none', 'real', 'distilled'])
    parser.add_argument('--distilled-replay-dir', type=str,
                        help='Path containing task_XX exports; {seed} and {dataset} placeholders are supported.')
    parser.add_argument('--distilled-replay-source', choices=['images', 'bundle', 'auto'])
    parser.add_argument('--strict-distilled-replay', dest='distilled_replay_strict',
                        action=argparse.BooleanOptionalAction, default=None,
                        help='Fail instead of silently training when any old-task export is missing.')
    parser.add_argument('--enable-replay', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--real-replay-ipc', type=int)
    parser.add_argument('--replay-batch-size', type=int)
    parser.add_argument('--seed', type=int, nargs='+', help='Override the config seed list.')
    parser.add_argument('--results-file', type=str, help='Write machine-readable run summaries to this JSON file.')
    parser.add_argument('--output-dir', type=str, help='Override the default logs/<dataset>/<tasks> directory.')

    return parser


if __name__ == '__main__':
    main()
