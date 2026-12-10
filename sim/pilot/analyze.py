"""Fail closed on missing cases, unresolved frequencies and short records."""

import argparse
import json
from pathlib import Path
import numpy as np

from cfd.signals_v2 import peak
from cfd.scenarios_v2 import APPROVED_PRODUCTION_RANGES
from cfd.solver_v2 import Grid, HEIGHT
from .run_pilot import CASES, CONFIGS, params
from .acoustics import diagnostics

LIMITS = dict(cd=.05, cl=.10, st=.03, **{f'profile{idx}': .05 for idx in range(3)})


def distance(first, second):
    return float(np.linalg.norm(np.subtract(first, second)))


def relative(delta, reference):
    norm = float(np.linalg.norm(reference))
    return float(delta/norm) if norm else (0. if delta == 0 else np.inf)


def quantities(cd, cl, profiles, interval):
    return dict(cd=cd.mean(), cl=cl.std(), st=peak(cl, interval)[0],
                **{f'profile{idx}': profiles[:, idx].mean(axis=0) for idx in range(3)})


def summarize(data):
    interval = float(data['interval'])
    cd, cl = data['cd'], data['cl']
    profiles, probes = data['profiles'], data['probes']
    coords = (np.arange(profiles.shape[-1])+.5)*float(data['dx'])
    target = (np.arange(72)+.5)*2.4/72
    profiles = np.array([[np.interp(target, coords, section) for section in frame] for frame in profiles])
    means = quantities(cd, cl, profiles, interval)
    signals = np.column_stack((cl, probes))
    peaks = np.array([peak(signal, interval)[0] for signal in signals.T])
    cycles = peaks*(len(cl)-1)*interval
    width = max(12, round(3/(interval*peaks[0]))) if np.isfinite(peaks[0]) else len(cl)+1
    blocks = [slice(start, start+width) for start in range(0, len(cl)-width+1, width)]
    local = [quantities(cd[sl], cl[sl], profiles[sl], interval) for sl in blocks]
    errors = {key: relative(np.linalg.norm(np.std([sample[key] for sample in local], axis=0, ddof=1)),
                            means[key]) if len(local) >= 2 else np.inf for key in means}
    uncertainty = np.std([[peak(col, interval)[0] for col in signals[sl].T] for sl in blocks],
                         axis=0, ddof=1) if len(blocks) >= 2 else np.full(4, np.nan)
    mass, inlet, outlet = [np.diff(np.r_[data['initial_'+key], data[key]]) for key in ('mass','flux_in','flux_out')]
    valid_flux = int(data.get('flux_version', 0)) == 3
    residual = np.max(abs(inlet-outlet-mass))/np.mean(abs(inlet)) if valid_flux and np.mean(inlet) > 0 else np.nan
    current_stationarity = int(data.get('stationarity_version', 0)) == 2
    gates = dict(stationarity=current_stationarity and bool(data['stationary']), record=bool(np.all(cycles >= 30)),
                 frequency=bool(np.all(abs(peaks[1:]-peaks[0]) <= np.hypot(uncertainty[1:], uncertainty[0]))),
                 mach=data['mach'].max() <= .2, density=data['rho_min'].min() >= .97 and data['rho_max'].max() <= 1.03,
                 flux=residual <= .01, production_length=not bool(data['smoke']))
    height_cells = HEIGHT/float(data['dx'])
    lattice_speed = interval*height_cells/int(data['stride'])
    acoustic_st = height_cells/(4*np.sqrt(3)*data['solid_mask'].shape[1]*lattice_speed)
    padded_st = acoustic_st*data['solid_mask'].shape[1]/(data['solid_mask'].shape[1]+2*int(data['sponge_cells']))
    core_cells = np.count_nonzero(data['solid_mask'] == 0)
    fluid_cells = core_cells + 2*int(data['sponge_cells'])*data['solid_mask'].shape[0]
    acoustic = diagnostics(np.column_stack((data['total_mass'], data['mass'], signals, data['pressure_sections'],
                                           data['inlet_u_over_U'])), interval, fluid_cells, core_cells, acoustic_st, padded_st)
    return dict(metrics=means, mean_cl=cl.mean(), signal_sd=signals.std(axis=0), st_bin=1/(len(cl)*interval),
                padded_quarter_wave_st=padded_st, mean_inlet_u_over_U=data['inlet_u_over_U'].mean(), acoustic=acoustic,
                duct_quarter_wave_st=acoustic_st, archived_stationary=bool(data['stationary']),
                current_stationarity=current_stationarity,
                flux_measured=bool(valid_flux), block_relative_sd=errors, st=peaks, st_sd=uncertainty, cycles=cycles,
                blocks=len(blocks), flow_class=str(data['flow_class']), max_mach=data['mach'].max(),
                density=[data['rho_min'].min(),data['rho_max'].max()], max_flux_residual=residual,
                gates={key: bool(value) for key, value in gates.items()})


def order(coarse, middle, fine):
    """Solve ||Q1-Q2||/||Q2-Q3|| = (h1^p-h2^p)/(h2^p-h3^p) for positive p."""
    if np.ndim(coarse) == 0 and (coarse-middle)*(middle-fine) <= 0:
        return None
    ratio = relative(distance(coarse, middle), distance(middle, fine))
    def model(power):
        return np.expm1(power*np.log(2/1.5)) / -np.expm1(power*np.log(2/3))
    low, high = 1e-8, 32.
    if not model(low) <= ratio <= model(high):
        return None
    for _ in range(48):
        mid = (low+high)/2
        if model(mid) < ratio:
            low = mid
        else:
            high = mid
    return (low+high)/2


def differences(first, second):
    return {key: relative(distance(first[key], second[key]), second[key]) for key in LIMITS}


def outlet_check(base, extended):
    """Descriptive, not a fit of St: distinguish resolved shift from insufficient evidence."""
    shift = abs(base['st']-extended['st'])
    tolerance = np.maximum(np.hypot(base['st_sd'], extended['st_sd']), max(base['st_bin'], extended['st_bin']))
    status = 'unresolved'
    if np.isfinite(shift).all() and np.isfinite(tolerance).all():
        status = 'consistent' if (shift <= tolerance).all() else 'shifted'
    return dict(status=status, shift=shift, tolerance=tolerance)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def analyze(directory):
    cases, comparisons, grid_gates = {}, {}, {}
    expected_names = {f'case-{index:02d}.npz' for index in range(len(CASES))}
    unexpected = sorted(path.name for path in directory.glob('case-*.npz') if path.name not in expected_names)
    if unexpected:
        raise ValueError(f'unexpected pilot archives (mixed matrix?): {unexpected}')
    for index in range(len(CASES)):
        path = directory/f'case-{index:02d}.npz'
        if path.exists():
            with np.load(path) as data:
                corner, speed, (resolution, height, outlet) = CASES[index]
                grid = Grid(resolution, speed, height, outlet)
                expected = dict(solver_version=grid.solver_version, case_index=index, case_corner=corner,
                                case_config=index%len(CONFIGS), lattice_speed=speed, resolution=resolution,
                                height_factor=height, outlet_factor=outlet, smagorinsky=grid.smagorinsky,
                                ramp_times=grid.ramp_times, sponge_heights=grid.sponge_heights,
                                sponge_cells=round(grid.sponge_heights*HEIGHT/grid.dx), dx=grid.dx, **params(corner))
                for key, value in expected.items():
                    if key not in data or data[key].shape != () or data[key].item() != value:
                        raise ValueError(f'{path}: missing or mismatched {key}; expected {value!r}')
                if data['solid_mask'].shape != grid.shape:
                    raise ValueError(f'{path}: scored shape mismatch')
                cases[index] = summarize(data)
    for start in range(0, len(CASES), 5):
        if start+1 not in cases:
            continue
        middle = cases[start+1]['metrics']
        comparisons[start] = {}
        for offset, label in ((3, 'height_relative'), (4, 'outlet_relative')):
            if start+offset in cases:
                comparisons[start][label] = differences(cases[start+offset]['metrics'], middle)
        if start+4 in cases:
            comparisons[start]['outlet_wake_check'] = outlet_check(cases[start+1], cases[start+4])
        if start+2 not in cases:
            continue
        fine = cases[start+2]['metrics']
        diffs = comparisons[start]['grid_relative'] = differences(middle, fine)
        if start not in cases:
            continue
        coarse = cases[start]['metrics']
        comparisons[start]['observed_order'] = {key: order(coarse[key], middle[key], fine[key]) for key in LIMITS}
        grid_gates[start] = {**{key: diffs[key] <= limit for key, limit in LIMITS.items()},
            'uncertainty': all(cases[start+idx]['block_relative_sd'][key] < limit
                               for idx in range(3) for key, limit in LIMITS.items())}
    passed = (len(cases) == len(CASES) and all(all(row['gates'].values()) for row in cases.values()) and
              all(all(grid_gates[start].values()) for start in range(0, len(CASES), len(CONFIGS))))
    return clean(dict(passed=passed, by_lattice_speed={str(Grid().speed): passed}, solver_version=Grid().solver_version,
                      design_version=params(0)['design_version'], approved_production_ranges=APPROVED_PRODUCTION_RANGES,
                      missing=sorted(set(range(len(CASES)))-cases.keys()), cases=cases,
                      grid_gates=grid_gates, comparisons=comparisons))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.in_dir)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    (args.out_dir/'pilot.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    def verdict(value):
        return 'PASS' if value else 'FAIL'
    rows = [f'# Moving-road tunnel quality gate: {verdict(report["passed"])}', '',
            f'Matrix completeness: {verdict(not report["missing"])}. Missing: {report["missing"]}', '']
    if report['approved_production_ranges'] is None:
        rows.extend(['Production on hold: no shedding-qualified design range (separate from this grid gate).', ''])
    rows.extend(f'- Lattice speed {speed}: {verdict(status)}' for speed, status in report['by_lattice_speed'].items())
    for section, entries in [('Case', {idx: val['gates'] for idx,val in report['cases'].items()}),
                             ('Grid group', report['grid_gates'])]:
        for idx, gates in entries.items():
            unavailable = set()
            if section == 'Case':
                case = report['cases'][idx]
                if not case['flux_measured']:
                    unavailable.add('flux')
                if not case['current_stationarity']:
                    unavailable.add('stationarity')
            rows.append(f'- {section} {idx}: '+', '.join(
                f'{key}: {"UNVERIFIED" if key in unavailable else verdict(value)}' for key,value in gates.items()))
    for start, comparison in report['comparisons'].items():
        if 'outlet_wake_check' in comparison:
            rows.append(f'- Group {start} wake frequencies vs extended outlet: {comparison["outlet_wake_check"]["status"]}')
    rows += ['', 'Outlet-length checks are descriptive: even a consistent frequency is not proof of physical shedding.',
             'See pilot.json for measured values, mass spectra, pressure phases, block scatter and domain sensitivities.']
    (args.out_dir/'pilot.md').write_text('\n'.join(rows)+'\n')
