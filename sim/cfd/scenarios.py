"""Scrambled Latin hypercube for a low-Re 2D model, not production RANS/LES."""

import numpy as np


RANGES = {
    "inflow_speed": (10., 40.),
    "slant_angle": (0., 40.),
    "ground_clearance": (0.10, 0.25),
    "reynolds_number": (220., 650.),
}


def scenario(index, n, seed):
    if not 0 <= index < n:
        raise ValueError("index must be in [0,n)")
    rng = np.random.default_rng(seed)
    result = {}
    for name, (low, high) in RANGES.items():
        samples = (rng.permutation(n) + rng.random(n)) / n
        result[name] = float(low + samples[index] * (high - low))
    return result
