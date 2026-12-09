"""Small interface-v2 fixture: steady and periodic wakes behind a rectangular mask."""
import argparse
from pathlib import Path

import numpy as np


def fixture(ids):
    rows, cols = np.indices((8, 20))
    mask = (rows >= 2) & (rows < 6) & (cols >= 3) & (cols < 7)
    envelope = (cols > 6) * np.exp(-((rows-3.5)/3)**2)
    fields = []
    for index, ident in enumerate(ids):
        phase = 2*np.pi*np.arange(144)[:, None, None]/16 - cols/3 + ident*.1
        amplitude = (index % 2 == 0) * envelope
        speed = 10. + index
        axial = speed * (1 - .2*envelope + .1*amplitude*np.cos(phase))
        vertical = speed * .15 * amplitude * np.sin(phase)
        pressure = speed**2 * .03 * amplitude * np.cos(phase)
        fields.append(np.stack((axial, vertical, pressure)) * (~mask))
    count = len(ids)
    axial, vertical, pressure = np.swapaxes(np.array(fields, dtype=np.float32), 0, 1)
    speeds = 10. + np.arange(count)
    return dict(velocity_x=axial, velocity_y=vertical, pressure=pressure, solid_mask=np.tile(mask, (count, 1, 1)).astype('f4'), inflow_speed=speeds, slant_angle=2.*np.arange(count), ground_clearance=np.full(count, .05), reynolds_number=20*speeds, dt=.01/speeds, condition_id=np.array(ids, dtype='i8'), flow_class=np.array(['periodic' if index%2 == 0 else 'steady' for index in range(count)], dtype='<U10'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for index, split in enumerate(('train_pool', 'val', 'test_id', 'test_ood_slant', 'test_ood_speed')):
        np.savez(args.directory / (split+'.npz'), **fixture([2*index, 2*index+1]))


if __name__ == '__main__':
    main()
