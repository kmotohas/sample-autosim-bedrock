"""Build a validation-only AutoSim application from interface-v2 split files."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DATASET = 'vehicle_wake'
FIELDS = ('velocity_x', 'velocity_y', 'pressure')
SCALARS = ('inflow_speed', 'slant_angle', 'ground_clearance', 'reynolds_number')
STARTS = (0, 24, 48, 72)
END = 140


def subset(ids, order, size):
    sequence = json.loads(Path(order).read_text())
    if (len(set(sequence)) != len(ids) or len(sequence) != len(ids) or
            set(sequence) != set(ids.tolist()) or not 1 <= size <= len(sequence)):
        raise ValueError('expected a permutation of unique training IDs and a valid training size')
    rows = {int(value): index for index, value in enumerate(ids)}
    return [rows[value] for value in sequence[:size]]


def draft(ny, nx, objective='main'):
    if objective not in ('main', 'e6'):
        raise ValueError('objective must be main or e6')
    spec = {'schema': 'autosim-problem/1', 'id': DATASET,
            'description': f'Confined moving-road vehicle tunnel, 6.4 m x 2.4 m, {nx} x {ny} cell centers. '
            'x right, y up. Velocity inlet, zero-gradient outlet, rolling road, free-slip ceiling, '
            'stationary bounce-back vehicle. Gauge pressure is Pa-like; solids contain zeros. dt in seconds.',
            'fields': {key: {'unit': unit} for key, unit in zip(FIELDS, ('m/s', 'm/s', 'Pa'))},
            'staticFields': {'solid_mask': {'description': 'One in vehicle, zero in fluid.'}},
            'scalars': {key: {'unit': unit} for key, unit in zip(SCALARS, ('m/s', 'deg', 'm', '1'))},
            'dt': {'array': 'dt'}, 'windows': {'input': 4, 'horizon': 64, 'stride': 24},
            'split': {'rule': 'column', 'key': 'split'}, 'penalties': {'dynamics': False, 'variance': False},
            'goal': {'question': 'Can four frames predict 64 steps of wake evolution on unseen conditions?',
                     'hypothesis': 'Recent velocities, pressure and geometry improve on persistence.',
                     'criteria': ['Minimize late-horizon masked validation vRMSE for velocity.']},
            'defaultMetric': 'valMainVrmse', 'metrics': {'file': 'metric.py', 'functions': [
                {'name': 'valMainVrmse', 'direction': 'lower', 'function': 'main_vrmse', 'unit': '1',
                 'description': 'Fluid-cell velocity vRMSE, mean of steps 33–64.'}]}}


    if objective == 'e6':
        spec['defaultMetric'] = 'valE6'
        description = 'Minimize main + 1.0 * late wake vRMSE (steps 33-64, fluid cells downstream of the body) + 0.25 * min(3, abs(log10(predicted / true wake fluctuation KE over steps 1-64))).'
        spec['goal']['criteria'] = [description]
        spec['metrics']['functions'].append(dict(name='valE6', direction='lower', function='e6', unit='1', description=description))
    return spec


def prepare(train_pool, val, order, size, stage, objective='main'):
    with np.load(train_pool) as train, np.load(val) as valid:
        ids, val_ids = train['condition_id'], valid['condition_id']
        rows = subset(ids, order, size)
        if np.intersect1d(ids, val_ids).size or np.unique(val_ids).size != len(val_ids):
            raise ValueError('condition IDs overlap or repeat')
        arrays = {}
        for key in (*FIELDS, *SCALARS, 'solid_mask', 'dt'):
            first, second = train[key], valid[key]
            if key in FIELDS:
                if min(first.shape[1], second.shape[1]) < END:
                    raise ValueError('canonical windows need at least 140 frames')
                first, second = first[:, :END], second[:, :END]
            arrays[key] = np.concatenate((first[rows], second))
        arrays['split'] = np.array(['train'] * size + ['val'] * len(val_ids))
        np.savez(stage / 'trajectories.npz', **arrays)
        (stage / 'draft.json').write_text(json.dumps(draft(*arrays['solid_mask'].shape[-2:], objective)))
        shutil.copyfile(Path(__file__).with_name('metric.py'), stage / 'metric.py')


def build(train_pool, val, order, size, app, data_dir=None, objective='main'):
    """data_dir: where trajectories.npz lives (default: beside the app as <app>-data).

    AutoSim hashes every file of an application directory with a whole-file read at run start, and
    Node cannot read a file of 2 GiB or more, so the trajectories are referenced in place with
    --data-root instead of being copied into the app. The data root stays hidden from the agent.
    """
    app = Path(app).resolve()
    data_dir = Path(data_dir).resolve() if data_dir else app.with_name(app.name + '-data')
    app.parent.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=app.parent) as temp:
        stage = Path(temp)
        prepare(train_pool, val, order, size, stage, objective)
        data = data_dir / 'trajectories.npz'
        shutil.move(stage / 'trajectories.npz', data)
        command = ['autosim', 'problem', 'new', '--data', str(data), '--data-root',
                   '--draft', str(stage / 'draft.json'), '--out', str(app)]
        subprocess.run([*command, '--check'], check=True)
        subprocess.run(command, check=True, env={**os.environ, 'AUTOSIM_INTERNAL_STATIC_FIELDS': '1'})
    init = app / '__init__.py'
    original = init.read_text()
    marker = '    yield registry.ProblemSpec(\n'
    if original.count(marker) != 1:
        raise ValueError('unsupported AutoSim scaffold template')
    init.write_text(original.replace(marker, marker + '        n_scored_fields=2,\n'))
    access = app / 'access' / (DATASET + '.py')
    original = access.read_text()
    switch = 'os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "")'
    if original.count(switch) != 1:
        raise ValueError('unsupported AutoSim static-field loader')
    access.write_text(original.replace(switch, 'os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "1")'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('train-pool', 'val', 'order', 'app'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--train-size', required=True, type=int)
    parser.add_argument('--objective', choices=('main', 'e6'), default='main')
    args = parser.parse_args()
    build(args.train_pool, args.val, args.order, args.train_size, args.app, objective=args.objective)
