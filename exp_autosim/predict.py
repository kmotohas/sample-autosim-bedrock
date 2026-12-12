"""Fit a Python candidate on the selected training windows, then predict from inputs only."""
import argparse
import ctypes
import ctypes.util
import inspect
import json
import os
import platform
import random
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from build_app import END, FIELDS, SCALARS, STARTS, subset


def disable_network():
    """Install an inherited Linux seccomp filter before loading any candidate code."""
    lib = ctypes.CDLL(ctypes.util.find_library('seccomp') or 'libseccomp.so.2')
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError('cannot create seccomp filter')
    try:
        for name in ('socket', 'socketpair', 'connect', 'io_uring_setup'):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(ctx, 0x00050001, number, 0) != 0:
                raise RuntimeError(f'cannot block {name}')
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError('cannot install network filter')
    finally:
        lib.seccomp_release(ctx)


def training(path, order, size):
    with np.load(path) as data:
        rows = subset(data['condition_id'], order, size)
        fields = np.stack([data[key][rows, :END] for key in FIELDS], axis=-1).astype(np.float32, copy=False)
        static = data['solid_mask'][rows, ..., None].astype(np.float32, copy=False)
        scalars = np.column_stack([data[key][rows] for key in SCALARS]).astype(np.float64, copy=False)
        dts = data['dt'][rows]
    if fields.shape[1] != END:
        raise ValueError('incomplete training trajectory')
    return [dict(data_in=trajectory[start:start+4].copy(), data_out=trajectory[start+4:start+68].copy(),
                 scalars=scalars[row].copy(), dt=float(dts[row]), static_fields=static[row].copy())
            for row, trajectory in enumerate(fields) for start in STARTS]


def worker(args):
    disable_network()
    random.seed(args.seed)
    np.random.seed(args.seed)
    begin = time.perf_counter()
    candidate = runpy.run_path(str(args.candidate))
    if callable(candidate.get('fit')):
        candidate['fit'](training(args.train_pool, args.order, args.train_size))
    rollout = candidate['rollout']
    signature = inspect.signature(rollout)
    try:
        signature.bind(None, None, None, 64, None)
    except TypeError:
        has_static = False
    else:
        has_static = True
    setup = time.perf_counter() - begin
    if args.timing:
        sys.path.append(str(Path(__file__).resolve().parents[1] / 'exp'))
        from timing_protocol import measure, window
        (history, mask, scalars, dt), case = window(args.inputs)
        params = (history.astype('float64'), scalars.astype('float64'), dt, 64)
        if has_static:
            params += (mask[..., None].astype('float64'),)
        def timed_call():
            result = rollout(*params)
            if not isinstance(result, np.ndarray) or result.shape != (64, *mask.shape, 3):
                raise ValueError('invalid candidate output')
            return np.ascontiguousarray(result[..., :2])
        record = measure('autosim', 'cpu', case, setup, 0., timed_call)
        record.update(train_size=args.train_size, run_label=args.run_label, seed=args.seed)
        args.out.write_text(json.dumps(record, allow_nan=False))
        return
    begin = time.perf_counter()
    with np.load(args.inputs) as data:
        if set(data.files) != {'frames', 'condition_id', 'start', 'dt', 'scalars', 'solid_mask'}:
            raise ValueError('inference requires inputs-only schema')
        frames, ids, starts = data['frames'], data['condition_id'], data['start']
        masks, scalars, dts = data['solid_mask'], data['scalars'], data['dt']
    if frames.ndim != 5 or frames.shape[1] != 4 or frames.shape[-1] != 3:
        raise ValueError('expected exactly four input frames and three fields')
    count, _, ny, nx, _ = frames.shape
    if (masks.shape != (count, ny, nx) or scalars.shape != (count, 4) or dts.shape != (count,)
            or starts.shape != (count,) or ids.shape != (count,) or not count):
        raise ValueError('invalid input dimensions')
    order = np.lexsort((starts, ids))
    if list(zip(ids[order], starts[order])) != [(cond, start) for cond in np.unique(ids) for start in STARTS]:
        raise ValueError('expected four distinct canonical windows per condition')
    pred = np.lib.format.open_memmap('pred.npy', mode='w+', dtype='float16', shape=(count, 64, ny, nx, 2))
    transfer = time.perf_counter() - begin
    def call(row):
        params = (frames[row].astype('float64'), scalars[row].astype('float64'), float(dts[row]), 64)
        if has_static:
            params += (masks[row, ..., None].astype('float64'),)
        begin = time.perf_counter()
        result = rollout(*params)
        duration = time.perf_counter() - begin
        if not isinstance(result, np.ndarray) or result.shape != (64, ny, nx, 3):
            raise ValueError('AutoSim requires a full (64, ny, nx, 3) trajectory')
        return result, duration
    elapsed = []
    for dest, row in enumerate(order):
        result, duration = call(row)
        elapsed.append(duration)
        pred[dest] = result[..., :2].astype(np.float32)
    repeated = [call(order[0])[1] for _ in range(20)]
    meta = dict(method=args.method, run_label=args.run_label, seed=args.seed,
                versions=dict(numpy=np.__version__, python=platform.python_version()),
                timing=dict(batch_size=1, steps=64, window_seconds=elapsed, setup_s=setup, input_transfer_s=transfer,
                            first_call_s=elapsed[0], repetitions=20, threads=8, architecture=platform.machine(),
                            median_s=float(np.median(repeated)), p95_s=float(np.percentile(repeated, 95)),
                            median_seconds=float(np.median(elapsed)), p95_seconds=float(np.percentile(elapsed, 95))))
    np.savez(args.out, pred=pred, condition_id=ids[order].astype('int64'), start=starts[order].astype('int64'),
             meta_json=np.array(json.dumps(meta)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('candidate', 'train-pool', 'order', 'inputs', 'out'):
        parser.add_argument('--' + flag, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--train-size', required=True, type=int)
    parser.add_argument('--run-label', required=True)
    parser.add_argument('--method', default='autosim')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('KIROCREW_SCRATCH')) as temp:
        env = {'PATH': os.defpath, 'HOME': temp, 'TMPDIR': temp, 'OPENBLAS_NUM_THREADS': '8',
               'MKL_NUM_THREADS': '8', 'OMP_NUM_THREADS': '8'}
        cmd = [sys.executable, str(Path(__file__).resolve()), '--worker']
        if args.timing:
            cmd.append('--timing')
            if 'TIMING_INSTANCE_TYPE' in os.environ:
                env['TIMING_INSTANCE_TYPE'] = os.environ['TIMING_INSTANCE_TYPE']
        for key, value in vars(args).items():
            if key not in ('worker', 'timing'):
                cmd.extend(['--' + key.replace('_', '-'), str(value)])
        subprocess.run(cmd, cwd=temp, env=env, check=True)


if __name__ == '__main__':
    main()
