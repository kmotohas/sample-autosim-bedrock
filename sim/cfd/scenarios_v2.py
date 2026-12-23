"""Independent Latin hypercubes; report (rather than silently resample) raster collisions."""

import argparse
import hashlib
import json
import numpy as np

from .solver_v2 import Grid, geometry

SIZES = dict(train_pool=384, val=32, test_id=64, test_ood_slant=32, test_ood_speed=32)
SCALARS = ('inflow_speed', 'slant_angle', 'ground_clearance', 'reynolds_number')
RE_PER_SPEED = 20.
SPEED_ID, SPEED_OOD = (10., 40.), (40., 50.)
SLANT_ID, SLANT_OOD = (0., 30.), (30., 40.)
CLEARANCE = (.1, .25)
APPROVED_PRODUCTION_RANGES = None


def design_version(re_per_speed=RE_PER_SPEED):
    return f'moving-road-design-2:k={float(re_per_speed)!r}'


def design(re_per_speed=RE_PER_SPEED, grid=Grid()):
    result, offset, reserved = {}, 0, set()
    for number, (split, size) in enumerate(SIZES.items()):
        rng = np.random.default_rng(1701+number)
        bounds = [SPEED_OOD if split == 'test_ood_speed' else SPEED_ID,
                  SLANT_OOD if split == 'test_ood_slant' else SLANT_ID, CLEARANCE]
        columns = [lo+(hi-lo)*(rng.permutation(size)+rng.random(size))/size for lo, hi in bounds]
        result[split] = []
        current = set()
        for index, values in enumerate(zip(*columns)):
            params = dict(zip(SCALARS, map(float, values)))
            for attempt in range(512):
                digest = np.packbits(geometry(params, grid)).tobytes()
                if digest not in reserved:
                    current.add(digest)
                    break
                for dim in (1, 2):
                    lo, hi = bounds[dim]
                    stratum = int(size*(values[dim]-lo)/(hi-lo))
                    params[SCALARS[dim]] = lo+(hi-lo)*(stratum+rng.random())/size
            else:
                raise RuntimeError(f'{split}:{index}: no distinct raster in LHS strata')
            params.update(condition_id=offset+index, reynolds_number=re_per_speed*values[0],
                          design_version=design_version(re_per_speed))
            if split.startswith('test_ood'):
                dims = [(2, np.ptp(CLEARANCE)), (0, np.ptp(SPEED_ID)) if split.endswith('slant') else (1, np.ptp(SLANT_ID))]
                pair = min(result['test_id'], key=lambda other: sum(
                    ((params[SCALARS[dim]]-other[SCALARS[dim]])/span)**2 for dim, span in dims))
                params['paired_id'] = pair['condition_id']
            result[split].append(params)
        offset += size
        reserved.update(current)
    return result


def manifest(grid):
    splits, masks = design(grid=grid), {}
    for split, rows in splits.items():
        for row in rows:
            digest = hashlib.sha256(np.packbits(geometry(row, grid)).tobytes()).hexdigest()
            masks.setdefault(digest, []).append((split, row['condition_id']))
    return dict(design_version=design_version(), approved_production_ranges=APPROVED_PRODUCTION_RANGES,
                splits=splits, cross_split_shapes=[rows for rows in masks.values()
                if len({split for split, _ in rows}) > 1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resolution', type=float, default=2.)
    print(json.dumps(manifest(Grid(parser.parse_args().resolution)), indent=2))
