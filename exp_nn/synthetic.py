"""Generate small interface-format CPU fixtures; no simulation or cloud access."""

from pathlib import Path

import numpy as np


def generate(directory, height=8, width=12):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:height, :width]
    for split, ids in [('train_pool', [5, 2, 3]), ('val', [8]), ('test_id', [11, 9])]:
        mask = np.broadcast_to((yy == height // 2) & (xx < 3), (len(ids), height, width)).astype('f4')
        pattern = np.cos(xx / width * 4) + np.sin(yy / height * 3)
        base = pattern[None, None] + np.sin(np.arange(140)[None, :, None, None] / 24) * 0.05
        base = (base * (1 - mask[:, None])).astype('f4')
        ones = np.ones(len(ids), dtype='f8')
        np.savez(directory / f'{split}.npz', velocity_x=base, velocity_y=-base, pressure=2 * base,
                 solid_mask=mask, condition_id=np.array(ids, dtype='i8'), dt=ones * 0.01,
                 inflow_speed=ones * 10, slant_angle=ones * 30, ground_clearance=ones * 0.1,
                 reynolds_number=ones * 1000, flow_class=np.full(len(ids), 'weak', dtype='<U10'))
