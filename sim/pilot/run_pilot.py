"""Array order: six corners × five .020 configurations (30 jobs)."""

import argparse
import os
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np

from cfd.run_scenario_v2 import generate
from cfd.scenarios_v2 import (APPROVED_PRODUCTION_RANGES, CLEARANCE, RE_PER_SPEED, SLANT_ID, SLANT_OOD,
                              SPEED_ID, SPEED_OOD, design_version)
from cfd.solver_v2 import Grid, PhysicalTunnel

CORNERS = [corner for index, corner in enumerate(product((SPEED_ID[0], SPEED_OOD[1]),
           (SLANT_ID[0], SLANT_OOD[1]), CLEARANCE)) if index not in (2, 5)]
CONFIGS = [(1.5, 1., 1.), (2., 1., 1.), (3., 1., 1.), (2., 1.5, 1.), (2., 1., 1.5)]
CASES = list(product(range(len(CORNERS)), (.020,), CONFIGS))


def params(corner):
    speed, angle, clearance = CORNERS[corner]
    return dict(inflow_speed=speed, slant_angle=angle, ground_clearance=clearance,
                reynolds_number=RE_PER_SPEED*speed, condition_id=corner, design_version=design_version())


def benchmark_config(config):
    resolution, height, outlet = config
    grid = Grid(resolution=resolution, height_factor=height, outlet_factor=outlet)
    tunnel = PhysicalTunnel(params(0), grid)
    for _ in range(64):
        tunnel.step()
    samples = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(128):
            tunnel.step()
        samples.append((perf_counter()-start)/128)
    cost = np.median(samples)
    warmup = (10*grid.shape[1]+9/.2*tunnel.height)/grid.speed
    return (f'core={grid.shape[::-1]} padded={tunnel.solid.shape[::-1]} Ulat={grid.speed}: {1000*cost:.3f} ms/step; '
            f'pilot={(warmup+30/.05*tunnel.height/grid.speed)*cost/3600:.3f} h; '
            f'production={(warmup+160*.3*tunnel.height/grid.speed)*cost/3600:.3f} h')


def benchmark():
    with get_context('spawn').Pool(1, maxtasksperchild=1) as pool:
        for result in pool.imap(benchmark_config, CONFIGS):
            print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--diagnostic-only', action='store_true', help='explicitly run an unqualified legacy corner')
    parser.add_argument('--min-st', type=float, default=.05)
    parser.add_argument('--cadence', type=float, default=.3)
    args = parser.parse_args()
    if args.bench:
        benchmark()
    else:
        if APPROVED_PRODUCTION_RANGES is None and not (args.smoke or args.diagnostic_only):
            parser.error('no shedding-qualified range; do not submit a pilot array. For a deliberate control use --diagnostic-only')
        if args.index is None or not 0 <= args.index < len(CASES) or args.out_dir is None:
            parser.error(f'supply --out-dir and index in [0,{len(CASES)-1}]')
        corner, inlet, (resolution, height, outlet) = CASES[args.index]
        data = generate(params(corner), Grid(resolution, inlet, height, outlet),
                        frames=16 if args.smoke else 160, cadence=args.cadence, pilot=True,
                        smoke=args.smoke, min_st=args.min_st)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir/f'case-{args.index:02d}.npz', **data, case_index=args.index,
                            case_corner=corner, case_config=args.index%len(CONFIGS))
