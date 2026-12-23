"""Matched coarse-grid acoustic screen; no case in this screen certifies the pilot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np

from cfd.solver import equilibrium
from cfd.solver_v2 import Grid, PhysicalTunnel
from cfd.signals_v2 import peak
from .run_pilot import params


def trace(job):
    corner, outlet, padded, directory = job
    grid = Grid(1.5, .02, outlet_factor=outlet, sponge_heights=2. if padded else 0., ramp_times=5. if padded else 0.)
    condition = params(corner)
    tunnel = PhysicalTunnel(condition, grid)
    stride = round(.25*tunnel.height/grid.speed)
    records = []
    for sample in range(4*(108+72)):
        for _ in range(stride):
            _, lift = tunnel.step()
        if sample >= 4*108:
            _, stats = tunnel.measure(condition['inflow_speed'], condition['ground_clearance'])
            records.append(np.r_[stats['total_mass'], stats['mass'], lift, stats['probes'],
                                 stats['pressure_sections'], stats['inlet_u_over_U']])
    path = directory/f'c{corner}-L{outlet}-pad{padded}.npz'
    np.savez(path, signals=records, interval=stride*grid.speed/tunnel.height, solver_version=grid.solver_version,
             fluid_cells=(~tunnel.solid).sum(), core_cells=(~tunnel.solid[:, tunnel.core]).sum(),
             acoustic_st=tunnel.height/(4*np.sqrt(3)*grid.shape[1]*grid.speed),
             padded_st=tunnel.height/(4*np.sqrt(3)*tunnel.solid.shape[1]*grid.speed))
    return str(path)


def spectrum(values):
    """Linearly detrend, Hann-window; scale such that bin power sums to variance in expectation."""
    time = np.arange(len(values), dtype='d')
    time -= time.mean()
    centered = values-values.mean(axis=0)
    detrended = centered - time[:, None]*(time@centered)/(time@time)
    window = np.hanning(len(time))
    transform = np.fft.rfft(detrended*window[:, None], axis=0)
    power = 2*abs(transform)**2/(len(time)*(window@window))
    power[0] *= .5
    if len(time)%2 == 0:
        power[-1] *= .5
    return transform, power


def diagnostics(signals, interval, fluid_cells, core_cells, acoustic_st, padded_st):
    """Mass power is per fluid cell squared; pressure phase references the first station."""
    values = np.array(signals, dtype='d', copy=True)
    raw_mass_sd = values[:, 0].std()
    values[:, 0] /= fluid_cells
    values[:, 1] /= core_cells
    if len(values)*interval*min(acoustic_st, padded_st) < 8:
        return dict(resolved=False)
    transform, power = spectrum(values)
    frequency = np.fft.rfftfreq(len(values), interval)

    def band(st):
        return abs(frequency-st) <= max(.1*st, 2*frequency[1])

    old, padded = band(acoustic_st), band(padded_st)
    if not old.any() or not padded.any():
        return dict(resolved=False)
    index = np.flatnonzero(old)[np.argmax(power[old, 0])]
    phases = np.angle(transform[index, 6:10]*transform[index, 6].conj(), deg=True)
    return dict(resolved=True, mass_sd=values[:, 0].std(), raw_mass_sd=raw_mass_sd, core_sd=values[:, 1].std(),
                old_band=power[old, 0].sum(), old_peak=power[index, 0], padded_band=power[padded, 0].sum(),
                core_old_band=power[old, 1].sum(), mass_st=frequency[index], pressure_degrees=phases,
                pressure_bin_rms=np.sqrt(power[index, 6:10]), wake_sd=values[:, 2:6].std(axis=0),
                wake_st=np.array([peak(col, interval)[0] for col in values[:, 2:6].T]), inlet=values[:, -1].mean())


def metrics(path):
    with np.load(path) as data:
        return diagnostics(**{key: data[key] for key in ('signals', 'interval', 'fluid_cells', 'core_cells',
                                                         'acoustic_st', 'padded_st')})


def pulse(side, padded):
    """Empty uniform duct: characteristic return/incident amplitude at the same probe."""
    grid = Grid(1.5, .02, sponge_heights=2. if padded else 0., ramp_times=0.)
    sound = 1/np.sqrt(3)
    direction = 1 if side == 'outlet' else -1
    traces = []
    for amplitude in (0., .001):
        tunnel = PhysicalTunnel(params(0), grid)
        tunnel.solid.fill(False)
        tunnel.links = [np.where(tunnel.solid) for _ in tunnel.links]
        face = tunnel.core.stop if direction == 1 else tunnel.core.start
        center = face-direction*4*tunnel.height
        probe = round(face-direction*2*tunnel.height)
        coord = np.arange(tunnel.solid.shape[1])+.5
        perturbation = amplitude*np.exp(-.5*((coord-center)/(.3*tunnel.height))**2)
        tunnel.f[:] = equilibrium(1+perturbation, grid.speed+direction*sound*perturbation, 0.)
        trace_values = []
        for _ in range(round(12*tunnel.height/(sound-grid.speed))):
            tunnel.step()
            rho, ux, _ = tunnel._column_moments(probe)
            row = grid.shape[0]//2
            trace_values.append((rho[row, 0], ux[row, 0]))
        traces.append(np.array(trace_values))
    density, velocity = (traces[1]-traces[0]).T
    time = (np.arange(len(density))+1)*sound/tunnel.height
    incident = abs(sound*density+direction*velocity)[(time>1) & (time<3.5)].max()
    returned = abs(sound*density-direction*velocity)[time>3.5].max()
    return float(returned/incident)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--pulse-only', action='store_true')
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    if args.pulse_only:
        for side, padded in product(('inlet', 'outlet'), (False, True)):
            print(side, 'padded', padded, 'return/incident amplitude', pulse(side, padded), flush=True)
        raise SystemExit(0)
    if not args.report_only:
        if any(args.out_dir.glob('c*-L*-pad*.npz')):
            parser.error('use a fresh output directory or --report-only')
        jobs = [(*case, args.out_dir) for case in product((0, 4), (1., 1.5), (False, True))]
        with ProcessPoolExecutor(8) as pool:
            list(pool.map(trace, jobs))
    for path in sorted(args.out_dir.glob('c*-L*-pad*.npz')):
        print(path.name, {key: np.asarray(value).tolist() for key,value in metrics(path).items()}, flush=True)
    for corner, outlet in product((0, 4), (1., 1.5)):
        pair = [args.out_dir/f'c{corner}-L{outlet}-pad{padded}.npz' for padded in (False, True)]
        if all(path.is_file() for path in pair):
            before, after = map(metrics, pair)
            print(f'corner={corner} outlet={outlet}: old-band normalized mass power after/before '
                  f'{after["old_band"]/before["old_band"]:.6g}; strongest in-band bin '
                  f'{after["old_peak"]/before["old_peak"]:.6g}; same scored core '
                  f'{after["core_old_band"]/before["core_old_band"]:.6g}')
