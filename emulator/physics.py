from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np


def trajectory(seed):
    rng = np.random.default_rng(seed)
    x = np.arange(64) / 64
    distance = (x - rng.random() + 0.5) % 1 - 0.5
    field = rng.uniform(0.5, 1.5) * np.exp(-0.5 * (distance / rng.uniform(0.04, 0.12)) ** 2)
    frames = [field]
    # Periodic upwind advection and centered diffusion, dt=0.01 s.
    for _ in range(23):
        left = np.roll(field, 1)
        right = np.roll(field, -1)
        field = field - 0.24 * (field - left) + 0.06 * (left - 2 * field + right)
        frames.append(field)
    return np.stack(frames)


def dataset():
    with ProcessPoolExecutor(max_workers=4) as workers:
        return np.stack(list(workers.map(trajectory, range(30))))


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, concentration=dataset())
