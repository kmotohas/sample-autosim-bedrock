"""Coarse shedding screen: paired-step forces, independent wake probes, fixed-time spectra."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np

from cfd.signals_v2 import peak, stationary
from cfd.solver_v2 import Grid, PhysicalTunnel


POINTS = list(product((300, 600, 900, 1200, 1500), (.1, .175, .25), (0, 25)))
DESIGN = 'shedding-map-1'


def assess(record, interval, settled, bounds):
    signals = record[:, 1:]
    peaks, power = np.array([peak(signal, interval) for signal in signals.T]).T
    rms = signals.std(axis=0)
    valid = np.isfinite(peaks).all()
    cycles = (len(record)-1)*interval*peaks
    agree = bool(valid and np.ptp(peaks) <= .05*np.median(peaks))
    physical = bool(bounds[0] >= .97 and bounds[1] <= 1.03 and bounds[2] <= .2)
    robust = bool(physical and settled and agree and min(cycles) >= 15 and min(power) >= .65
                  and rms[0] >= .01 and min(rms[1:]) >= .001 and max(rms[1:]) >= .01)
    return dict(st=peaks, concentration=power, fluctuation_rms=rms, cycles=cycles, agree=agree,
                physical=physical, robust=robust)


def compare_grid(coarse, medium):
    """Relative change from the finer reference, separately for lift and each probe."""
    for key in ('index', 'reynolds', 'gap', 'angle', 'cs', 'solver_version', 'design_version'):
        if coarse[key] != medium[key]:
            raise ValueError(f'grid comparison differs in {key}')
    if coarse['resolution'] != 1.5 or medium['resolution'] != 2:
        raise ValueError('expected coarse and medium grids')
    if 'st' not in coarse or 'st' not in medium:
        return False, np.full(4, np.nan)
    relative = np.abs(coarse['st']-medium['st'])/medium['st']
    return bool(coarse['robust'] and medium['robust'] and np.all(relative <= .03)), relative


def record_summary(case):
    """Continue the same forward-only settling check if it timed out before recording."""
    history = case['samples']
    start = int(case['start'])
    interval = float(case['interval'])
    width = round(15/interval)
    settled = bool(case['settled'])
    if not settled:
        for candidate in range(start+width, len(history)-12, width):
            if stationary(history[:candidate], width):
                start, settled = candidate, True
                break
    record = history[start:]
    return dict(**assess(record, interval, settled, case['bounds']), settled=settled,
                start_time=start*interval, duration=(len(record)-1)*interval,
                probe_rms=np.sqrt(np.mean(record[:, 2:]**2, axis=0)))


def table(directory, extension=None):
    """Format the map from stored samples; dash means unresolved, not zero."""
    def fmt(values):
        return '/'.join(f'{value:.3g}' if np.isfinite(value) else '—' for value in values)
    print('| Re_L | G (m) | slant (°) | r | Cs | finite / density-Mach / settled / agree / robust | window H/U | ρ min–max | Mach max | St lift/P1/P2/P3 | probe RMS/U P1/P2/P3 | probe fluct. RMS/U P1/P2/P3 | lift fluct. RMS |')
    print('|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|---|---:|')
    files = {path.name: path for path in directory.glob('point-*.npz')}
    missing = [index for index in range(len(POINTS)) if f'point-{index:02d}-r1.5-cs0.npz' not in files]
    if missing:
        raise ValueError(f'incomplete coarse shedding map; missing points {missing}')
    if extension:
        for path in extension.glob('point-*.npz'):
            if path.name not in files:
                raise ValueError(f'no matching baseline for {path.name}')
            with np.load(path) as new, np.load(files[path.name]) as old:
                for key in ('solver_version', 'design_version', 'index', 'resolution', 'cs', 'interval'):
                    if new[key] != old[key]:
                        raise ValueError(f'extension differs in {key}: {path}')
                if new['settle_extra'] <= old.get('settle_extra', 60.):
                    raise ValueError(f'not an extended settling screen: {path}')
            files[path.name] = path
    for name in sorted(files):
        path = files[name]
        with np.load(path) as case:
            finite = not case['diverged']
            result = record_summary(case) if finite else {}
            flags = [finite]+[result.get(key, False) for key in ('physical', 'settled', 'agree', 'robust')]
            flags = '/'.join('Y' if value else 'N' for value in flags)
            low, high, mach = case['bounds'] if finite else case['bounds_all']
            if finite:
                signals = (f'{fmt(result["st"])} | {fmt(result["probe_rms"])} | '
                           f'{fmt(result["fluctuation_rms"][1:])} | {result["fluctuation_rms"][0]:.3g}')
            else:
                signals = '— | — | — | —'
            print(f'| {case["reynolds"]} | {case["gap"]} | {case["angle"]} | {case["resolution"]:g} | '
                  f'{case["cs"]:g} | {flags} | {result.get("duration", 0):g} | {low:.5f}–{high:.5f} | {mach:.4f} | {signals} |')
    print()
    for name in sorted(name for name in files if '-r2-' in name):
        with np.load(files[name]) as medium, np.load(files[name.replace('-r2-', '-r1.5-')]) as coarse:
            def outcome(case):
                summary = record_summary(case) if not case['diverged'] else dict(robust=False)
                return {**{key: case[key] for key in ('index', 'reynolds', 'gap', 'angle', 'cs', 'solver_version',
                                                       'design_version', 'resolution')}, **summary}
            passed, shifts = compare_grid(outcome(coarse), outcome(medium))
            print(f'- Point {medium["index"]}: grid check {"PASS" if passed else "NOT CONFIRMED"}; relative frequency changes {fmt(shifts)}')


def run(job):
    directory, index, resolution, cs, settle_extra = job
    reynolds, gap, angle = POINTS[index]
    condition = dict(reynolds_number=reynolds, ground_clearance=gap, slant_angle=angle, inflow_speed=20.)
    grid = Grid(resolution=resolution, smagorinsky=cs)
    tunnel = PhysicalTunnel(condition, grid)
    stride = round(.2*tunnel.height/grid.speed)
    interval = stride*grid.speed/tunnel.height
    width = round(15/interval)
    earliest = int(np.ceil(10*grid.shape[1]*grid.speed**-1/stride))
    latest = earliest+round(settle_extra/interval)
    length = int(np.ceil(160/interval))+1
    history, parity, extrema = [], [], []
    start, settled, diverged = None, False, False
    try:
        with np.errstate(invalid='raise', over='raise', divide='raise'):
            for sample in range(latest+length):
                for _ in range(stride-2):
                    tunnel.step()
                first = tunnel.step()
                second = tunnel.step()
                _, stats = tunnel.measure(20., gap)
                history.append(np.r_[(np.array(first)+second)/2, stats['probes']])
                parity.append((first[1]-second[1])/2)
                extrema.append((stats['rho_min'], stats['rho_max'], stats['mach']))
                count = sample+1
                if start is None and count >= earliest and ((count-earliest)%width == 0 or count == latest):
                    settled = stationary(history, width)
                    if settled or count == latest:
                        start = count
                if start is not None and count >= start+length:
                    break
    except FloatingPointError:
        diverged = True
    samples = np.array(history).reshape(-1, 5)
    extrema = np.array(extrema).reshape(-1, 3)
    def limits(values):
        return [values[:, 0].min(), values[:, 1].max(), values[:, 2].max()] if len(values) else [np.nan]*3
    results = dict(solver_version=grid.solver_version, design_version=DESIGN, index=index, reynolds=reynolds,
                   gap=gap, angle=angle, resolution=resolution, cs=cs, diverged=diverged, interval=interval,
                   settle_extra=settle_extra,
                   start=-1 if start is None else start, settled=settled, samples=samples, parity=parity,
                   bounds_all=limits(extrema), bounds=limits(extrema[start:] if start is not None else extrema[:0]))
    if not diverged:
        results.update(assess(samples[start:], interval, settled, results['bounds']))
    path = directory/f'point-{index:02d}-r{resolution:g}-cs{cs:g}.npz'
    np.savez_compressed(path, **results)
    print(path.name, 'diverged', diverged, 'robust', results.get('robust', False), flush=True)
    return diverged


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resolution', type=float, default=1.5)
    parser.add_argument('--points', type=int, nargs='+', default=range(len(POINTS)))
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--settle-extra', type=float, default=60.)
    parser.add_argument('--extension-dir', type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    if args.report_only:
        table(args.out_dir, args.extension_dir)
        raise SystemExit(0)
    if args.workers < 1 or args.resolution not in (1.5, 2.) or not np.isfinite(args.settle_extra) or args.settle_extra < 0:
        parser.error('use a positive worker count, r=1.5 or 2, and finite nonnegative settling allowance')
    if any(index not in range(len(POINTS)) for index in args.points) or len(set(args.points)) != len(args.points):
        parser.error('points must be distinct valid map indices')
    if any(next(args.out_dir.glob(f'point-{index:02d}-r{args.resolution:g}-cs*.npz'), None) for index in args.points):
        parser.error('choose a fresh output directory for this grid')
    jobs = [(args.out_dir, index, args.resolution, 0., args.settle_extra) for index in args.points]
    with ProcessPoolExecutor(args.workers) as pool:
        failures = [index for index, failed in zip(args.points, pool.map(run, jobs)) if failed]
        list(pool.map(run, [(args.out_dir, index, args.resolution, .12, args.settle_extra) for index in failures]))
