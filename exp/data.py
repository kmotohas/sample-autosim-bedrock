"""Shared interface v2 reader; map arrays to disk rather than loading a split into RAM."""
import json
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


class SelectedTrajectories:
    """Redirect trajectory indices without copying a multi-GB field out of its mmap."""

    def __init__(self, field, rows):
        self.field, self.rows = field, rows
        self.shape = (len(rows), *field.shape[1:])

    def __getitem__(self, key):
        row, *rest = key if isinstance(key, tuple) else (key,)
        return self.field[(self.rows[row], *rest)]


def training_subset(data, size, order_path):
    ids = data['condition_id'].tolist()
    if size is None:
        return data, dict(train_size=len(ids), train_condition_ids=ids)
    if not 0 < size <= len(ids):
        raise ValueError('train-size exceeds available conditions or is not positive')
    order = json.loads(Path(order_path).read_text())
    if len(set(ids)) != len(ids) or sorted(order) != sorted(ids):
        raise ValueError('condition order must be a permutation of the training IDs')
    by_id = {ident: index for index, ident in enumerate(ids)}
    selected = order[:size]
    rows = np.array([by_id[ident] for ident in selected])
    subset = {key: SelectedTrajectories(data[key], rows) for key in (*FIELDS, 'solid_mask')}
    subset.update({key: data[key][rows] for key in (*SCALARS, 'dt', 'condition_id')})
    return subset, dict(train_size=size, train_condition_ids=selected)


@contextmanager
def mapped(path, required=None):
    """Extract named npy members into private temporary storage for read-only mmap."""
    with tempfile.TemporaryDirectory(dir=os.getenv('KIROCREW_SCRATCH')) as temp, zipfile.ZipFile(path) as archive:
        if required is not None and sorted(archive.namelist()) != sorted(key + '.npy' for key in required):
            raise ValueError('expected an inputs-only archive')
        arrays = {}
        for member in archive.namelist():
            if Path(member).name != member or not member.endswith('.npy'):
                raise ValueError(f'Unexpected NPZ member: {member}')
            local = Path(temp, member)
            with archive.open(member) as src, local.open('wb') as dest:
                shutil.copyfileobj(src, dest)
            arrays[member[:-4]] = np.load(local, mmap_mode='r', allow_pickle=False)
        yield arrays


@contextmanager
def inputs(path):
    with mapped(path, ('frames', 'dt', 'scalars', 'condition_id', 'start', 'solid_mask')) as data:
        ids, starts = data['condition_id'], data['start']
        pairs = [(int(ident), start) for ident in np.unique(ids) for start in STARTS]
        if not pairs or list(zip(ids, starts)) != pairs:
            raise ValueError('noncanonical input windows')
        count, height, width = data['solid_mask'].shape
        if (count != len(pairs) or data['frames'].shape != (count, 4, height, width, 3)
                or data['scalars'].shape != (count, 4) or data['dt'].shape != (count,)):
            raise ValueError('incorrect input dimensions')
        yield data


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
