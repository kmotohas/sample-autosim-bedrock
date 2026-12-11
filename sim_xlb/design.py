"""Deterministic XLB production design, independent of the NumPy reference."""

import numpy as np

from sim.cfd.scenarios_v2 import SCALARS, SIZES
from sim.cfd.solver_v2 import Grid, geometry


def version(upstream_h):
    if upstream_h not in (2, 8, 16):
        raise ValueError('unsupported upstream distance')
    return f'xlb-production-1:upstream={upstream_h}H'


def design(upstream_h=16):
    tag = version(upstream_h)
    result, used, offset = {}, set(), 0
    for split_number, (split, size) in enumerate(SIZES.items()):
        rng = np.random.default_rng(41601 + split_number)
        speed_min, speed_span = (40., 10.) if split.endswith('ood_speed') else (10., 30.)
        angle_min, angle_span = (25., 10.) if split.endswith('ood_slant') else (0., 25.)
        speeds = speed_min + speed_span*(rng.permutation(size)+rng.random(size))/size
        angles = rng.permutation(size)
        for restart in range(40):
            available = list(rng.permutation(size))
            rows, masks = [], set()
            for index, angle_bin in enumerate(angles):
                for attempt in range(128):
                    position = rng.integers(len(available))
                    angle = angle_min + angle_span*(angle_bin+rng.random())/size
                    clearance = .25 + .15*(available[position]+rng.random())/size
                    row = dict(zip(SCALARS, (speeds[index], angle, clearance, 600+30*(speeds[index]-10))))
                    digest = np.packbits(geometry(row, Grid())).tobytes()
                    if digest not in used and digest not in masks:
                        break
                else:
                    break
                available.pop(position)
                masks.add(digest)
                row.update(condition_id=offset+index, design_version=tag)
                if split.startswith('test_ood'):
                    key, span = ('inflow_speed', 30.) if split.endswith('slant') else ('slant_angle', 25.)
                    pair = min(result['test_id'], key=lambda other: ((other[key]-row[key])/span)**2 +
                               ((other['ground_clearance']-clearance)/.15)**2)
                    row['paired_id'] = pair['condition_id']
                rows.append(row)
            if len(rows) == size:
                break
        else:
            raise RuntimeError(f'{split}: could not assign distinct scored rasters within LHS strata')
        result[split] = rows
        used.update(masks)
        offset += size
    return result
