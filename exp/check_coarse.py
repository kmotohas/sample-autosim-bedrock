"""Score the first canonical validation windows; workers share read-only memory maps."""
import argparse
import itertools
import multiprocessing
from pathlib import Path

import numpy as np

from baselines.coarse_lbm import CoarseLBM
from baselines.models import Persistence
from data import FIELDS, H, frames, inputs, mapped
from eval.score import bounds, ranked


def score_window(task):
    method, number = task
    ident, start = int(observed['condition_id'][number]), int(observed['start'][number])
    row = rows[ident]
    model = Persistence() if method == 'persistence' else CoarseLBM(method)
    mask = observed['solid_mask'][number].astype(bool)
    scalars = observed['scalars'][number]
    prediction = model.predict(observed['frames'][number], mask, scalars, observed['dt'][number]).astype('f2')
    target = frames(truth, row, slice(start+4, start+4+H), FIELDS[:2])
    scores, failed = ranked(prediction, target, mask, scalars[0], bounds(truth, row, mask))
    return method, scores[32:].mean(), failed.any()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    methods = ['persistence', 'eq', 'neq']
    with mapped(args.directory/'val.npz') as truth, inputs(args.directory/'val_inputs.npz') as observed:
        rows = {int(ident): index for index, ident in enumerate(truth['condition_id'])}
        if not 0 < args.windows <= len(observed['start']):
            parser.error('invalid window count')
        with multiprocessing.get_context('fork').Pool(args.workers) as pool:
            results = pool.map(score_window, itertools.product(methods, range(args.windows)))
        for method in methods:
            subset = [(score, failed) for key, score, failed in results if key == method]
            scores, failures = zip(*subset)
            print(method, len(scores), np.mean(scores), sum(failures))
