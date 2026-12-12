"""Write interface §4 predictions, timing resident batch-one rollouts separately from I/O."""

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data import STARTS
from engine import configure, Dynamics


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(checkpoint, path, device):
    sys.path.append(str(Path(__file__).resolve().parents[1] / 'exp'))
    from timing_protocol import elapsed, measure, window
    (history, mask, scalars, dt), case = window(path)
    begin = perf_counter()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    configure(config['seed'], 8)
    net = Dynamics(config['model'], config['width'], state['stats'])
    net.load_state_dict(state['state'])
    net.to(device).eval()
    sync(device)
    setup = perf_counter() - begin
    host = tuple(torch.from_numpy(array).unsqueeze(0) for array in
                 (history.transpose(0, 3, 1, 2), mask[None], np.array([dt, *scalars], 'f4')))
    fence = lambda _: sync(device)
    inputs, transfer = elapsed(lambda: tuple(tensor.to(device) for tensor in host), fence)
    return measure(config['model'], device, case, setup, transfer if device == 'cuda' else 0.,
                   lambda: torch.stack(list(net.velocity(*inputs)), 1), fence, lambda value: value.cpu(),
                   torch.cuda.get_device_name() if device == 'cuda' else None)


@torch.inference_mode()
def predict(checkpoint, data_dir, split, out, run_label, device, threads=8):
    if not run_label or Path(run_label).name != run_label or run_label in ('.', '..'):
        raise ValueError('run label must be a single directory name')
    begin = perf_counter()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    configure(config['seed'], threads)
    net = Dynamics(config['model'], config['width'], state['stats'])
    net.load_state_dict(state['state'])
    net.to(device).eval()
    destination = out / 'predictions' / config['model'] / run_label / f'{split}.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    sync(device)
    setup = perf_counter() - begin
    with np.load(data_dir / f'{split}_inputs.npz', allow_pickle=False) as dataset, tempfile.TemporaryDirectory() as tmp:
        if set(dataset.files) != {'condition_id', 'start', 'frames', 'solid_mask', 'scalars', 'dt'}:
            raise ValueError('expected inputs-only archive')
        ids, starts = dataset['condition_id'], dataset['start']
        if list(zip(ids, starts)) != [(ident, start) for ident in np.unique(ids) for start in STARTS]:
            raise ValueError('noncanonical inputs')
        frames, masks = dataset['frames'], dataset['solid_mask']
        static = np.column_stack((dataset['dt'], dataset['scalars'])).astype('f4')
        if frames.shape != (len(ids), 4, *masks.shape[1:], 3):
            raise ValueError('invalid input dimensions')
        shape = (len(ids), 64, *masks.shape[1:], 2)
        buffer = np.lib.format.open_memmap(Path(tmp) / 'pred.npy', mode='w+', dtype=np.float16, shape=shape)
        for index in range(len(ids)):
            host = map(torch.from_numpy, (frames[index].transpose(0, 3, 1, 2), masks[index, None], static[index]))
            transfer_start = perf_counter()
            inputs = tuple(tensor.unsqueeze(0).to(device) for tensor in host)
            sync(device)
            if index == 0:
                transfer = perf_counter() - transfer_start
                durations = []
                for _ in range(21):
                    begin = perf_counter()
                    result = torch.stack(list(net.velocity(*inputs)), 1)
                    sync(device)
                    durations.append(perf_counter() - begin)
                timing = dict(setup_s=setup, input_transfer_s=transfer, first_call_s=durations[0],
                              repetitions=20, batch_size=1, steps=64, median_s=float(np.median(durations[1:])),
                              p95_s=float(np.percentile(durations[1:], 95)))
                begin = perf_counter()
                output = result[0].movedim(1, -1).to(torch.float16).cpu().numpy()
                timing['output_cast_transfer_s'] = perf_counter() - begin
            else:
                result = torch.stack(list(net.velocity(*inputs)), 1)
                output = result[0].movedim(1, -1).to(torch.float16).cpu().numpy()
            buffer[index] = output
        hardware = (torch.cuda.get_device_name(device) if torch.device(device).type == 'cuda'
                    else platform.processor() or platform.machine())
        meta = dict(method=config['model'], run_label=run_label, seed=config['seed'], timing=timing,
                    versions=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version.split()[0]),
                    device=str(device), hardware=hardware, threads=threads)
        np.savez(destination, pred=buffer, start=np.array(starts, dtype=np.int64), condition_id=np.array(ids),
                 meta_json=json.dumps(meta))
    return destination


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--data-dir', type=Path, required=True)
    cli.add_argument('--split', choices=['train_pool', 'val', 'test_id', 'test_ood_slant', 'test_ood_speed'], required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--run-label', required=True)
    cli.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cli.add_argument('--threads', type=int, default=8)
    predict(**vars(cli.parse_args()))
