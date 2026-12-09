"""Shared interface v2 reader; map arrays to disk rather than loading a split into RAM."""
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

FIELDS = ('velocity_x', 'velocity_y', 'pressure')
SCALARS = ('inflow_speed', 'slant_angle', 'ground_clearance', 'reynolds_number')
STARTS = (0, 24, 48, 72)
H = 64


@contextmanager
def mapped(path):
    """Extract named npy members into private temporary storage for read-only mmap."""
    with tempfile.TemporaryDirectory(dir=os.getenv('KIROCREW_SCRATCH')) as temp, zipfile.ZipFile(path) as archive:
        arrays = {}
        for member in archive.namelist():
            if Path(member).name != member or not member.endswith('.npy'):
                raise ValueError(f'Unexpected NPZ member: {member}')
            local = Path(temp, member)
            with archive.open(member) as src, local.open('wb') as dest:
                shutil.copyfileobj(src, dest)
            arrays[member[:-4]] = np.load(local, mmap_mode='r', allow_pickle=False)
        yield arrays


def frames(data, index, time, fields=FIELDS):
    return np.stack([data[key][index, time] for key in fields], axis=-1)


def conditions(data):
    return np.column_stack([data[key] for key in SCALARS])


def windows(data):
    ids = data['condition_id']
    if len(set(ids)) != len(ids) or data['velocity_x'].shape[1] < max(STARTS) + 4 + H:
        raise ValueError('Duplicate condition IDs or insufficient rollout frames')
    for index in np.argsort(ids):
        for start in STARTS:
            yield index, int(ids[index]), start
