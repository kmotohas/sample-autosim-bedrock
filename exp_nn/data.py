"""Memory-map NPZ fields after streaming extraction, without holding a split in RAM."""

import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

FIELDS = ('velocity_x', 'velocity_y', 'pressure')
STATIC = ('dt', 'inflow_speed', 'slant_angle', 'ground_clearance', 'reynolds_number')
STARTS = (0, 24, 48, 72)


class Split:
    def __init__(self, path):
        self.tmp = tempfile.TemporaryDirectory(prefix='autosim-nn-')
        self.arrays = {}
        with zipfile.ZipFile(path) as archive:
            for key in (*FIELDS, *STATIC, 'solid_mask', 'condition_id'):
                dest = Path(self.tmp.name) / (key + '.npy')
                with archive.open(dest.name) as source, dest.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                self.arrays[key] = np.load(dest, mmap_mode='r')
        self.ids = self.arrays['condition_id']
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('duplicate condition_id')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.arrays.clear()
        self.tmp.cleanup()

    def window(self, row, start, horizon):
        frames = np.stack([self.arrays[key][row, start:start + 4 + horizon] for key in FIELDS], axis=1)
        mask = self.arrays['solid_mask'][row].copy()[None]
        scalars = np.array([self.arrays[key][row] for key in STATIC], dtype=np.float32)
        return tuple(map(torch.from_numpy, (frames, mask, scalars)))

    def scoring(self):
        if not len(self.ids) or self.arrays[FIELDS[0]].shape[1] < max(STARTS) + 68:
            raise ValueError('empty or too short for canonical scoring windows')
        return ((row, start) for row in np.argsort(self.ids) for start in STARTS)


def subset(split, size):
    if not 0 < size <= len(split.ids):
        raise ValueError('train-size exceeds available conditions or is not positive')
    order = np.random.default_rng(0).permutation(np.argsort(split.ids))
    return order[:size], split.ids[order].tolist()


def statistics(split, rows):
    """Equal-weight fluid observations; combine per-condition moments in float64."""
    means, scales = [], []
    for key in FIELDS:
        total = square = count = 0
        for row in rows:
            values = split.arrays[key][row][:, split.arrays['solid_mask'][row] == 0].astype(np.float64)
            total += values.sum()
            square += np.square(values).sum()
            count += values.size
        if not count:
            raise ValueError('no fluid cells')
        means.append(total / count)
        scales.append(max(square / count - means[-1]**2, 0)**0.5)
    static = np.stack([split.arrays[key][rows] for key in STATIC], axis=1)
    return {key: torch.tensor(value, dtype=torch.float32) for key, value in
            [('mean', means), ('scale', np.where(np.array(scales) > 1e-8, scales, 1)),
             ('static_mean', static.mean(0)), ('static_scale', np.where(static.std(0) > 1e-8, static.std(0), 1))]}


class Windows(torch.utils.data.Dataset):
    def __init__(self, split, rows, horizon):
        self.split, self.rows, self.horizon = split, rows, horizon
        self.starts = range(0, split.arrays[FIELDS[0]].shape[1] - 3 - horizon, 4)
        if not len(self.starts):
            raise ValueError('no training windows')

    def __len__(self):
        return len(self.rows) * len(self.starts)

    def __getitem__(self, index):
        row, col = divmod(index, len(self.starts))
        return self.split.window(self.rows[row], self.starts[col], self.horizon)
