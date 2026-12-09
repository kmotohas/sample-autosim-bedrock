"""Stack individual scenario files in filename order for AutoSim."""

import argparse
import json
from pathlib import Path

import numpy as np

from .scenarios import SCALARS
from .solver import NX, NY


DATASET_ID = 'vehicle_wake'
FIELDS = ('velocity_x', 'velocity_y')


def draft():
    return {
        'schema': 'autosim-problem/1', 'id': DATASET_ID,
        'description': ('Low-Re 2D side-profile tunnel, 6.4 m x 2.4 m; 128 x 48 cell centers '
                        'spaced 0.05 m. x right, y up. Velocity inlet, zero-gradient outlet, '
                        'rolling road, free-slip ceiling and stationary bounce-back body. '
                        'Velocity in m/s; body cells are zero. Frame interval in seconds.'),
        'fields': {key: {'unit': 'm/s'} for key in FIELDS},
        'scalars': {key: {'unit': unit} for key, unit in zip(SCALARS, ('m/s','deg','m','1'))},
        'staticFields': {'solid_mask': {'description': 'One inside vehicle, zero in fluid.'}},
        'aux': {'mean_cd': {'description': 'Frame-mean drag coefficient based on frontal height.'}},
        'dt': {'array': 'dt'}, 'windows': {'input': 4, 'horizon': 20, 'perTrajectory': 'first'},
        'split': {'rule': 'trajectory', 'seed': 17, 'fractions': {'val': 0.2,'test': 0.2}},
        'goal': {'question': 'Can four frames predict twenty frames of wake evolution for unseen shapes?',
                 'hypothesis': 'Geometry and recent advection improve velocity forecasts over persistence.',
                 'criteria': ['Reduce held-out velocity RMSE relative to persistence.',
                              'Preserve zero velocity in solid cells.']},
    }


def assemble(directory, output, draft_path):
    files = sorted(path for path in directory.glob('*.npz') if path.resolve() != output.resolve())
    if not files:
        raise ValueError('no scenario NPZs found')
    arrays = {key: [] for key in (*FIELDS, *SCALARS, 'dt', 'solid_mask', 'mean_cd')}
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            for key in arrays:
                value = data['cd'].mean() if key == 'mean_cd' else data[key]
                shape = (40, NY, NX) if key in FIELDS else (NY, NX) if key == 'solid_mask' else ()
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f'{path}: invalid {key}, expected finite {shape}')
                arrays[key].append(value)
    np.savez_compressed(output, **{key: np.stack(values) for key, values in arrays.items()})
    draft_path.write_text(json.dumps(draft(), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    for flag in ('in-dir', 'out-npz', 'out-draft'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    assemble(args.in_dir, args.out_npz, args.out_draft)


if __name__ == '__main__':
    main()
