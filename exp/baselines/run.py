"""Fit on train, select POD rank/ridge on val, write one canonical prediction archive."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from baselines.models import Analog, Persistence, PodAR, PodBasis
from data import FIELDS, H, conditions, frames, inputs, mapped, training_subset, windows
from eval.score import bounds, ranked


def infer(model, data, index, start):
    return model.predict(frames(data, index, slice(start, start+4)), data['solid_mask'][index].astype(bool), conditions(data)[index], data['dt'][index])


def fit(method, train, val, seed, ranks, alphas):
    if method == 'persistence':
        return Persistence(), {}
    if method == 'analog':
        return Analog(train), {}
    basis = PodBasis(train, max(ranks), seed)
    trials = []
    best = np.inf
    for rank in ranks:
        for alpha in alphas:
            model = PodAR(basis, rank, alpha)
            errors = []
            for index, _, start in windows(val):
                mask = val['solid_mask'][index].astype(bool)
                if start == 0:
                    limits = bounds(val, index, mask)
                truth = frames(val, index, slice(start+4, start+4+H), FIELDS[:2])
                pred = infer(model, val, index, start).astype(np.float16)
                scores, _ = ranked(pred, truth, mask, val['inflow_speed'][index], limits)
                errors.append(scores[32:].mean())
            loss = float(np.mean(errors))
            trials.append(dict(rank=rank, alpha=alpha, validation_main=loss))
            if loss < best:
                best, winner, config = loss, model, dict(trials[-1])
    return winner, dict(selected=config, trials=trials)


def write(model, data, output, meta):
    count = len(data['start'])
    output.parent.mkdir(parents=True, exist_ok=True)
    times = []
    with tempfile.TemporaryDirectory(dir=os.getenv('KIROCREW_SCRATCH')) as temp:
        array = np.lib.format.open_memmap(Path(temp, 'pred.npy'), mode='w+', dtype=np.float16, shape=(count, H, *data['solid_mask'].shape[1:], 2))
        for number in range(count):
            begin = time.perf_counter()
            array[number] = model.predict(data['frames'][number], data['solid_mask'][number].astype(bool),
                                          data['scalars'][number], data['dt'][number])
            times.append(time.perf_counter()-begin)
        meta['timing'] = dict(window_seconds_median=float(np.median(times)), window_seconds_p95=float(np.percentile(times, 95)))
        np.savez(output, pred=array, condition_id=data['condition_id'], start=data['start'], meta_json=json.dumps(meta))


def main():
    from contextlib import ExitStack
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('persistence', 'analog', 'pod'))
    parser.add_argument('--train', type=Path)
    parser.add_argument('--train-size', type=int)
    parser.add_argument('--order', type=Path)
    parser.add_argument('--val', type=Path)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out-root', type=Path, default=Path('predictions'))
    parser.add_argument('--run-label', default='default')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ranks', nargs='+', type=int, default=[8, 16, 32])
    parser.add_argument('--alphas', nargs='+', type=float, default=[.01, 1., 100.])
    args = parser.parse_args()
    if args.method != 'persistence' and not args.train or args.method == 'pod' and not args.val:
        parser.error('analog and pod require --train; pod also requires --val')
    with ExitStack() as stack:
        train = stack.enter_context(mapped(args.train)) if args.method != 'persistence' else None
        metadata = {}
        if train is not None:
            train, metadata = training_subset(train, args.train_size, args.order or args.train.with_name('condition_order.json'))
        elif args.train_size is not None:
            parser.error('persistence does not take --train-size')
        val = stack.enter_context(mapped(args.val)) if args.method == 'pod' else None
        model, extra = fit(args.method, train, val, args.seed, args.ranks, args.alphas)
        with inputs(args.input) as data:
            write(model, data, args.out_root / args.method / args.run_label / (args.input.stem.removesuffix('_inputs') + '.npz'), dict(method=args.method, run_label=args.run_label, seed=args.seed, versions=dict(numpy=np.__version__, interface=2), **metadata, **extra))


if __name__ == '__main__':
    main()
