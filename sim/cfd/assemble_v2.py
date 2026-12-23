"""Stream one NPY member at a time: memory is bounded by one trajectory field."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np

from .run_scenario_v2 import FIELDS
from .scenarios_v2 import SCALARS, SIZES, design_version
from .solver_v2 import Grid


def assemble(directory, output, split, size=None, frames=160, solver_id=None, design_id=None):
    """solver_id/design_id: the exact IDs every child must carry (default: the NumPy reference)."""
    size = SIZES[split] if size is None else size
    paths = [directory/split/f'{index:04d}.npz' for index in range(size)]
    offset = sum(list(SIZES.values())[:list(SIZES).index(split)])
    with np.load(paths[0]) as first:
        shape = first['solid_mask'].shape
    version = solver_id or Grid().solver_version
    design = design_id or design_version()
    for path in paths:
        with np.load(path) as row:
            if 'solver_version' not in row or row['solver_version'].item() != version:
                raise ValueError(f'{path}: incompatible solver_version')
            if 'design_version' not in row or row['design_version'].item() != design:
                raise ValueError(f'{path}: incompatible design_version')
    output.mkdir(exist_ok=True, parents=True)
    truth = {**{key: ('<f4', (frames, *shape)) for key in FIELDS}, 'solid_mask': ('<f4', shape),
             **{key: ('<f8', ()) for key in (*SCALARS, 'dt')},
             'condition_id': ('<i8', ()), 'flow_class': ('<U10', ())}
    forces = {key: ('<f8', (frames,)) for key in ('cd', 'cl')}
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for name, schema in [(split, truth), ('forces_'+split, {**forces, 'condition_id': ('<i8', ())})]:
            with ZipFile(Path(temp)/(name+'.npz'), 'w', ZIP_DEFLATED, allowZip64=True) as archive:
                archive.comment = f'{version}\ndesign_version={design}'.encode('ascii')
                for key, (dtype, tail) in schema.items():
                    with archive.open(key+'.npy', 'w', force_zip64=True) as member:
                        np.lib.format.write_array_header_2_0(member, dict(descr=dtype, fortran_order=False,
                                                                         shape=(size, *tail)))
                        for index, path in enumerate(paths):
                            with np.load(path) as row:
                                if key == 'condition_id' and (row[key] != offset+index or not row['stationary'] or row['smoke']):
                                    raise ValueError(f'{path}: ID mismatch, smoke or nonstationary record')
                                value = np.asarray(row[key], dtype=dtype)
                                if value.shape != tail or (value.dtype.kind != 'U' and not np.isfinite(value).all()):
                                    raise ValueError(f'{path}: invalid {key}')
                                member.write(value.tobytes())
        for file in Path(temp).iterdir():
            file.replace(output/file.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--split', choices=SIZES, required=True)
    parser.add_argument('--frames', type=int, default=160)
    parser.add_argument('--solver-id', help='required solver_version of every child (default: NumPy reference)')
    parser.add_argument('--design-id', help='required design_version of every child (default: scenarios_v2)')
    args = parser.parse_args()
    assemble(args.in_dir, args.out_dir, args.split, frames=args.frames, solver_id=args.solver_id, design_id=args.design_id)
