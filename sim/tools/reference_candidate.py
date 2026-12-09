import numpy as np


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window[-1])
    if static_fields is not None:
        last = np.where(np.asarray(static_fields)[..., :1] > 0.5, 0, last)
    return np.repeat(last[None], n_steps, axis=0)
