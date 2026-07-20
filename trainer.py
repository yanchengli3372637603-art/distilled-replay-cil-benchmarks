import os
import os.path
import sys
import logging
import copy
import time
import json
from pathlib import Path
import torch
import numpy as np
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters


def _parse_device_spec(device_spec):
    raw = str(device_spec).replace('，', ',')
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if len(parts) == 0:
        parts = ['0']
    train_part = parts[0]
    posteval_part = parts[1] if len(parts) > 1 else None
    return train_part, posteval_part, parts


def train(args):
    seed_list = copy.deepcopy(args['seed'])
    train_device_raw, posteval_device_raw, all_devices_raw = _parse_device_spec(copy.deepcopy(args['device']))

    summaries = []
    for seed in seed_list:
        seed_args = copy.deepcopy(args)
        seed_args['seed'] = seed
        seed_args['device'] = [train_device_raw]
        if posteval_device_raw is not None:
            seed_args['posteval_device'] = posteval_device_raw
        seed_args['all_cli_devices'] = all_devices_raw
        summaries.append(_train(seed_args))

    if args.get('results_file'):
        results_path = Path(args['results_file']).expanduser().resolve()
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open('w', encoding='utf-8') as handle:
            json.dump({'runs': summaries}, handle, indent=2, ensure_ascii=False)
        print(f'Wrote structured results to {results_path}')
    return summaries

def _train(args):
    logdir = args.get('output_dir') or 'logs/{}/{}_tasks'.format(args['dataset'], args['total_sessions'])
    args['logdir'] = logdir
    if not os.path.exists(logdir):
        os.makedirs(logdir)
    replay_algorithm = str(args.get('replay_algorithm', 'macil')).replace(os.sep, '_')
    replay_source = str(args.get('replay_data_source', 'distilled')).replace(os.sep, '_')
    logfilename = os.path.join(logdir, '{}_{}_{}_ca-{}_msc-{}_cc-{}_rank-{}_{}_{}_{}-{}'.format(
        args['seed'], replay_algorithm, replay_source, args["ca"], args["msc"], args["cc"],
        args['rank'], args["lora_type"], args['model_name'], args['optim'], args['lrate']))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(filename)s] => %(message)s',
        handlers=[
            logging.FileHandler(filename=logfilename + '.log'),
            logging.StreamHandler(sys.stdout)
        ],
        force=True,
    )
    print(logfilename)
    _set_random(args)
    _set_device(args)
    print_args(args)
    data_manager = DataManager(
        args['dataset'], 
        args['shuffle'], 
        args['seed'], 
        args['init_cls'], 
        args['increment'], 
        args
    )
    model = factory.get_model(args['model_name'], args)


    cnn_curve, cnn_curve_with_task, nme_curve, cnn_curve_task = {'top1': []}, {'top1': []}, {'top1': []}, {'top1': []}
    final_forgetting = None
    final_backward = None
    for task_id in range(data_manager.nb_tasks):
        logging.info('All params: {}'.format(count_parameters(model._network)))
        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))
        time_start = time.time()
        cnn_accy, cnn_accy_with_task, nme_accy, cnn_accy_task = model.eval_task()
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))
        if hasattr(model, 'run_post_eval_hooks'):
            hook_start = time.time()
            model.run_post_eval_hooks()
            hook_end = time.time()
            logging.info('Post-eval hook time:{}'.format(hook_end - hook_start))
        model.after_task()

        logging.info('CNN: {}'.format(cnn_accy['grouped']))
        cnn_curve['top1'].append(cnn_accy['top1'])
        cnn_curve_with_task['top1'].append(cnn_accy_with_task['top1'])
        cnn_curve_task['top1'].append(cnn_accy_task)
        logging.info('CNN top1 curve: {}'.format(cnn_curve['top1']))
        logging.info('CNN top1 with task curve: {}'.format(cnn_curve_with_task['top1']))
        logging.info('CNN top1 task curve: {}'.format(cnn_curve_task['top1']))

        if task_id > 0:
            diagonal = np.diag(model.acc_matrix)
            forgetting = np.mean((np.max(model.acc_matrix, axis=1) -
                                model.acc_matrix[:, task_id])[:task_id])
            backward = np.mean((model.acc_matrix[:, task_id] - diagonal)[:task_id])
            final_forgetting = float(forgetting)
            final_backward = float(backward)

            result_str = "Forgetting: {:.4f}\tBackward: {:.4f}".format(forgetting, backward)
            logging.info(result_str)

    logging.info('Accuracy Matrix: \n {}'.format(model.acc_matrix.T.round(2)))
    logging.info('Average Accuracy: {}'.format(np.mean(cnn_curve['top1'])))
    logging.info('Last Accuracy: {}'.format(cnn_curve['top1'][-1]))
    return {
        'seed': int(args['seed']),
        'algorithm': replay_algorithm,
        'replay_source': replay_source,
        'dataset': args['dataset'],
        'task_top1': [float(value) for value in cnn_curve['top1']],
        'average_accuracy': float(np.mean(cnn_curve['top1'])),
        'last_accuracy': float(cnn_curve['top1'][-1]),
        'forgetting': final_forgetting,
        'backward_transfer': final_backward,
        'accuracy_matrix': model.acc_matrix.T.round(4).tolist(),
        'replay_audit': getattr(model, 'replay_audit', []),
        'log_file': str(Path(logfilename + '.log').resolve()),
    }

def _set_device(args):
    device_type = args['device']
    gpus = []

    for device in device_type:
        device_str = str(device).strip()
        if device_str in ('-1', 'cpu'):
            resolved = torch.device('cpu')
        elif device_str.startswith('cuda:'):
            resolved = torch.device(device_str)
        else:
            resolved = torch.device('cuda:{}'.format(device_str))
        gpus.append(resolved)

    args['device'] = gpus


def _set_random(args):
    torch.manual_seed(args['seed'])
    torch.cuda.manual_seed(args['seed'])
    torch.cuda.manual_seed_all(args['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info('{}: {}'.format(key, value))
    if 'posteval_device' in args:
        logging.info('posteval_device(resolved from --device if provided): {}'.format(args['posteval_device']))

