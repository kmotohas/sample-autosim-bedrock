"""Time the baseline implementation, including materializing its resident velocity output."""
from contextlib import ExitStack
from time import perf_counter

import numpy as np

from baselines.run import fit
from data import mapped, training_subset
from timing_protocol import measure, window


def benchmark(method, inputs, train=None, val=None, size=None, order=None, seed=0):
    args, case = window(inputs)
    with ExitStack() as stack:
        begin = perf_counter()
        training = stack.enter_context(mapped(train)) if train else None
        valid = stack.enter_context(mapped(val)) if val else None
        metadata = {}
        if training is not None:
            training, metadata = training_subset(training, size, order)
        if method == 'coarse_lbm':
            from baselines.coarse_lbm import CoarseLBM
            model = CoarseLBM('eq')
        elif method == 'hybrid':
            import torch
            from baselines.hybrid import Hybrid, train as fit_hybrid
            torch.set_num_threads(8)
            model = Hybrid(seed, 'cpu')
            fit_hybrid(model, training, valid, 3, seed)
        elif method in ('persistence', 'analog', 'pod'):
            model, _ = fit(method, training, valid, seed, [8, 16, 32], [.01, 1., 100.])
        else:
            raise ValueError('unknown baseline')
        def rollout():
            return np.ascontiguousarray(model.predict(*args))
        return dict(measure(method, 'cpu', case, perf_counter()-begin, 0., rollout), seed=seed, **metadata)
