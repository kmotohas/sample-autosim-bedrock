"""Generate one v2 condition. Diagnostics stay private to the reference generator."""

import argparse
import os
from pathlib import Path
import numpy as np

from .scenarios_v2 import APPROVED_PRODUCTION_RANGES, RE_PER_SPEED, SIZES, design
from .signals_v2 import classify, peak, stationary
from .solver_v2 import Grid, HEIGHT, PhysicalTunnel

FIELDS = ('velocity_x', 'velocity_y', 'pressure')


def generate(params, grid=Grid(), frames=160, cadence=.3, max_blocks=24,
             pilot=False, smoke=False, min_st=.05):
    if frames < 1 or cadence <= 0 or max_blocks < 3 or min_st <= 0:
        raise ValueError('invalid sampling configuration')
    tunnel = PhysicalTunnel(params, grid)
    stride = max(1, round(cadence*tunnel.height/grid.speed)) if not smoke else 1
    interval = stride*grid.speed/tunnel.height
    speed, clearance = params['inflow_speed'], params['ground_clearance']
    warmup = int(np.ceil(10*grid.shape[1]/grid.speed)) if not smoke else 2
    for _ in range(warmup):
        tunnel.step()

    def sample():
        for _ in range(stride):
            cd, cl = tunnel.step()
        field, stats = tunnel.measure(speed, clearance)
        return field, dict(cd=cd, cl=cl, **stats)

    history, stable = [], False
    longest_block = max(12, int(np.ceil(3/(min_st*interval))))
    width = max(12, round(3/(.2*interval))) if not smoke else 2
    for _ in range(max_blocks if not smoke else 1):
        for _ in range(width):
            _, stats = sample()
            history.append(np.r_[stats['cd'], stats['cl'], stats['probes']])
        check = np.array(history[-3*width:])[:, 1:]
        freq = peak(check[:, np.argmax(check.std(axis=0))], interval)[0]
        periodic_record = np.isfinite(freq) and freq >= min_st
        quiet_record = np.max(check.std(axis=0)) < .001
        if periodic_record:
            width = min(longest_block, max(6, round(3/(freq*interval))))
        elif not quiet_record:
            width = min(longest_block, 2*width)
        stable = bool((periodic_record or quiet_record) and stationary(history, width))
        if stable:
            break

    count = max(frames, int(np.ceil(30/(min_st*interval)))+1) if pilot and not smoke else frames
    _, initial = tunnel.measure(speed, clearance)
    samples = {}
    for _ in range(count):
        field, stats = sample()
        if not pilot:
            stats.update(zip(FIELDS, field))
        for key, value in stats.items():
            samples.setdefault(key, []).append(value)
    data = {key: np.asarray(values) for key, values in samples.items()}
    signals = np.column_stack([data['cl'], data['probes']])
    return dict(**params, **data, solid_mask=tunnel.solid[:, tunnel.core].astype('f'), dt=interval*HEIGHT/speed,
                flow_class=np.array(classify(signals, interval), dtype='<U10'), interval=interval,
                stationary=stable, stationarity_version=2, warmup_steps=warmup, stationarity_samples=len(history), stride=stride,
                initial_mass=initial['mass'], initial_flux_in=initial['flux_in'],
                initial_flux_out=initial['flux_out'], flux_version=3, dx=grid.dx,
                lattice_speed=grid.speed, smagorinsky=grid.smagorinsky, smoke=smoke,
                solver_version=grid.solver_version, resolution=grid.resolution, height_factor=grid.height_factor,
                outlet_factor=grid.outlet_factor, sponge_cells=tunnel.pad, ramp_times=grid.ramp_times,
                sponge_heights=grid.sponge_heights, min_st=min_st, cadence=cadence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    parser.add_argument('--split', choices=SIZES, required=True)
    parser.add_argument('--out', type=Path, required=True, help='directory for numbered scenario files')
    parser.add_argument('--frames', type=int, default=160)
    parser.add_argument('--cadence', type=float, default=.3)
    parser.add_argument('--max-blocks', type=int, default=24)
    parser.add_argument('--resolution', type=float, default=2.)
    parser.add_argument('--lattice-speed', type=float, default=Grid().speed)
    parser.add_argument('--re-per-speed', type=float, default=RE_PER_SPEED)
    parser.add_argument('--diagnostic-only', action='store_true', help='explicitly run one unqualified design control')
    args = parser.parse_args()
    if APPROVED_PRODUCTION_RANGES is None and not args.diagnostic_only:
        parser.error('production is on hold: no shedding-qualified range. For a deliberate control use --diagnostic-only')
    if args.index is None or not 0 <= args.index < SIZES[args.split]:
        parser.error('index outside split')
    grid = Grid(args.resolution, args.lattice_speed)
    params = design(args.re_per_speed, grid)[args.split][args.index]
    data = generate(params, grid, args.frames, args.cadence, args.max_blocks)
    path = args.out/args.split/f'{args.index:04d}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    print(f'{path}: stationary={data["stationary"]} class={data["flow_class"]}', flush=True)


if __name__ == '__main__':
    main()
