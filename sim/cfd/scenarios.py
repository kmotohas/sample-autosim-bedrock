"""Scrambled Latin hypercube for a low-Re 2D model, not production RANS/LES.

The body and the (effective) fluid are fixed, so the Reynolds number follows
the inflow speed: Re = RE_PER_SPEED * U. The effective viscosity is far above
air so that the 2D lattice stays stable and resolved (Re 120-480).
"""

import numpy as np


RANGES = {
    "inflow_speed": (10., 40.),
    "slant_angle": (0., 40.),
    "ground_clearance": (0.10, 0.25),
}
RE_PER_SPEED = 12.0  # 1/(m/s): Re = U * L / nu_eff with L = 1.8 m body length
SCALARS = (*RANGES, "reynolds_number")


def scenario(index, n, seed):
    if not 0 <= index < n:
        raise ValueError("index must be in [0,n)")
    rng = np.random.default_rng(seed)
    result = {}
    for name, (low, high) in RANGES.items():
        samples = (rng.permutation(n) + rng.random(n)) / n
        result[name] = float(low + samples[index] * (high - low))
    result["reynolds_number"] = RE_PER_SPEED * result["inflow_speed"]
    return result
