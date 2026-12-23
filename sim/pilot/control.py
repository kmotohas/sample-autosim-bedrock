"""Matched cylinder/vehicle controls using the reference solver, not a separate benchmark kernel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time
import numpy as np

from cfd.signals_v2 import levels, peak, stationary
from cfd.solver import Tunnel, equilibrium
from cfd.solver_v2 import FRONT, HEIGHT, LENGTH, Grid, PhysicalTunnel
from pilot.shedding import assess


class CylinderTunnel(PhysicalTunnel):
    """Uniform-flow slip channel, or parabolic-inflow stationary channel for DFG 2D-2."""

    def __init__(self, reynolds, collision, blockage=.1, confined=False):
        diameter = 20
        self.fixed_walls, self.slip_floor = confined, not confined
        height, length, upstream = (4.1, 22, 2) if confined else (1/blockage, 15, 4)
        grid = Grid(resolution=diameter/12, height_factor=height/4,
                    outlet_factor=(length*HEIGHT-FRONT-LENGTH)/(6.4-FRONT-LENGTH))
        rows, cols = np.indices(grid.shape) + .5
        self.center = 2*diameter if confined else grid.shape[0]/2
        mask = (rows-self.center)**2 + (cols-upstream*diameter)**2 <= (diameter/2)**2
        fraction = rows[:, :1].astype('f')/grid.shape[0]
        self.profile = 6*fraction*(1-fraction) if confined else 1.
        if collision not in ('bgk', 'regularized'):
            raise ValueError('unknown collision')
        self.collision = collision
        super().__init__({'reynolds_number': reynolds}, grid, core_mask=mask, viscous_length=HEIGHT)
        self.inlet = equilibrium(1., self.speed*self.profile, 0.)
        self.tail = self.pad+(upstream+.5)*diameter

    @property
    def inlet_speed(self):
        return self.drive*self.profile

    def seed(self):
        """One transverse perturbation at t=5D/U; density and non-equilibrium are unchanged."""
        rho, ux, uy = self.moments()
        rows, cols = np.indices(rho.shape, dtype='f')+.5
        pulse = .02*self.speed*np.exp(-((rows-self.center)**2+(cols-self.tail-self.height)**2)/self.height**2)
        pulse[self.solid] = 0
        self.f += equilibrium(rho, ux, uy+pulse)-equilibrium(rho, ux, uy)

    def observations(self):
        rho, ux, uy = self.moments()
        cols = np.array(self.tail + self.height*np.array([.5, 1, 2]), int)
        probes = uy[int(self.center)-1:int(self.center)+1, cols-1].mean(axis=0)
        probes += uy[int(self.center)-1:int(self.center)+1, cols].mean(axis=0)
        return probes/(2*self.speed), (rho.min(), rho.max(), np.hypot(ux, uy).max()*np.sqrt(3))


def run(spec):
    directory, kind, reynolds, collision, gap, angle, factor, duration = spec
    if kind in ('cylinder', 'confined'):
        tunnel = CylinderTunnel(reynolds, collision, blockage=.1/factor, confined=kind=='confined')
    else:
        tunnel = PhysicalTunnel(dict(reynolds_number=reynolds, ground_clearance=gap, slant_angle=angle),
                                Grid(resolution=1.5, height_factor=factor))
    name = f'{kind}-{reynolds}-{collision}-g{gap:g}-a{angle}-h{factor:g}'
    stride = round(.25*tunnel.height/tunnel.speed)
    interval = stride*tunnel.speed/tunnel.height
    history, bounds = [], []
    started = time.monotonic()
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for index in range(1, round(duration/interval)+1):
            for _ in range(stride-2):
                tunnel.step()
            first = np.array(tunnel.step())
            force = (first+tunnel.step())/2
            if kind in ('cylinder', 'confined'):
                if index == round(5/interval):
                    tunnel.seed()
                probes, extrema = tunnel.observations()
            else:
                _, stats = tunnel.measure(20., gap)
                probes, extrema = stats['probes'], [stats['rho_min'], stats['rho_max'], stats['mach']]
            history.append(np.r_[force, probes])
            bounds.append(extrema)
            if index % round(5/interval) == 0 or index == round(duration/interval):
                temp = directory/(name+'.part.npz')
                np.savez(temp, interval=interval, samples=history, extrema=bounds,
                         solver=tunnel.grid.solver_version, collision=collision, resolution=tunnel.grid.resolution,
                         reynolds=reynolds, reference={'cylinder':'D', 'confined':'DFG', 'vehicle':'L'}[kind],
                         gap=gap, angle=angle, factor=factor, seconds=time.monotonic()-started)
                temp.replace(directory/(name+'.npz'))
    return name


REFERENCE = {100: (.1649, 1.317, .2224), 200: (.1958, 1.316, .4678)}


class ShearChannel(Tunnel):
    """Periodic x, free-slip y: u=A cos(ky) decays as exp(-nu k²t)."""

    slip_floor = True

    def boundaries(self):
        pass


def effective_viscosity(reynolds, collision, wavelength):
    tunnel = ShearChannel.__new__(ShearChannel)
    tunnel.collision, tunnel.links = collision, []
    tunnel.solid = np.zeros((32, 4), bool)
    target = .02*20/reynolds
    tunnel.relaxation = 1/(.5+3*target)
    wave = 2*np.pi/wavelength
    mode = np.cos(wave*(np.arange(32, dtype='f')+.5))[:, None]
    tunnel.f = equilibrium(np.ones_like(tunnel.solid, dtype='f'), .01*mode, 0.)
    stride = round(.05/(target*wave**2))
    amplitudes = []
    for _ in range(12):
        for _ in range(stride):
            tunnel.step()
        amplitudes.append(np.mean(tunnel.moments()[1]*mode, dtype='d'))
    times = np.arange(1, 13)*stride
    return -np.polyfit(times[2:], np.log(amplitudes[2:]), 1)[0]/wave**2


def cycle_blocks_steady(record, interval, expected):
    """Test all full three-cycle blocks without amplitude bias from partial end cycles."""
    lift = record[:,1]-record[:,1].mean()
    indices = np.flatnonzero((lift[:-1] < 0) & (lift[1:] >= 0))
    zeros = indices-lift[indices]/(lift[indices+1]-lift[indices])
    if len(zeros) < 10 or np.any(abs(np.diff(zeros)*interval*expected-1) > .2):
        return False
    phase = np.arange(64)/64
    blocks = []
    for first in range(0, len(zeros)-3, 3):
        coords = np.concatenate([left+(right-left)*phase for left, right in
                                 zip(zeros[first:first+3], zeros[first+1:first+4])])
        blocks.append(levels(np.column_stack([np.interp(coords, np.arange(len(record)), column)
                                              for column in record.T])))
    return bool(np.all(np.ptp(blocks, axis=0) <= .01+.02*np.min(abs(np.array(blocks)), axis=0)))


def evaluate(data, fixed=False):
    """Pick a forward settling cut without looking at subsequent spectral peaks."""
    interval, samples, extrema = float(data['interval']), data['samples'], data['extrema']
    reference = str(data['reference'])
    cylinder = reference in ('D', 'DFG')
    expected = REFERENCE[int(data['reynolds'])][0] if reference == 'D' else .30188 if cylinder else .2
    if fixed and (not cylinder or len(samples)*interval < 170):
        raise ValueError('fixed cylinder holdout needs the complete 70–170D/U window')
    width = round(3/expected/interval)
    earliest = max(3*width, round((60 if cylinder else 10*6.4/HEIGHT)/interval))
    start = next((cut for cut in range(earliest, len(samples)-12, round(1/interval))
                  if stationary(samples[:cut], width)), None)
    settled = start is not None
    if fixed:
        start = round(70/interval)
        samples, extrema = samples[:round(170/interval)], extrema[:round(170/interval)]
        settled = cycle_blocks_steady(samples[start:], interval, expected)
    elif not settled:
        start = max(0, len(samples)-round(100/interval))
    record = samples[start:]
    bounds = [extrema[start:,0].min(), extrema[start:,1].max(), extrema[start:,2].max()]
    result = assess(record, interval, settled, bounds)
    halves = np.array_split(record, 2)
    half_st = np.array([peak(half[:,1], interval)[0] for half in halves])
    half_rms = np.array([half[:,1].std() for half in halves])
    reproducible = (np.isfinite(half_st).all() and np.ptp(half_st) <= .03*expected and
                    np.ptp(half_rms) <= .01+.05*half_rms.mean())
    usable = bool(result['robust'] and reproducible)
    passed = bool(cylinder and usable and np.all(abs(result['st']/expected-1) <= .05))
    return dict(**result, settled=settled, start=start*interval, end=len(samples)*interval,
                cd=record[:,0].mean(), half_st=half_st, half_rms=half_rms, bounds=bounds,
                force_extrema=np.stack((record[:,:2].min(axis=0), record[:,:2].max(axis=0))),
                probe_rms=np.sqrt(np.mean(record[:,2:]**2, axis=0)), usable=usable, passed=passed)


def summarize(path):
    with np.load(path) as data:
        result = evaluate(data)
        holdout = (evaluate(data, fixed=True) if str(data['reference']) == 'D' and
                   len(data['samples'])*data['interval'] >= 170 else None)
    return (f'{path.stem}: t {result["start"]:g}–{result["end"]:g}, Cd {result["cd"]:.4f}, '
            f'Cl/probe fluct RMS {result["fluctuation_rms"].round(4)}, St {result["st"].round(4)}, '
            f'halves {result["half_st"].round(4)}, power {result["concentration"].round(3)}, '
            f'probe RMS/U {result["probe_rms"].round(4)}, '
            f'rho/Mach {np.round(result["bounds"],4)}, settled {result["settled"]}, '
            f'usable {result["usable"]}, cylinder pass {result["passed"]}'
            + (f'; fixed holdout St {holdout["st"].round(4)}, pass {holdout["passed"]}' if holdout else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('cylinder', 'confined', 'vehicle', 'report', 'viscosity'))
    parser.add_argument('directory', type=Path, nargs='?')
    parser.add_argument('--duration', type=int, default=220)
    parser.add_argument('--factor', type=float, default=1.)
    parser.add_argument('--gaps', nargs='+', type=float, default=(.25, .4))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--collision', choices=('regularized', 'bgk', 'both'), default='both')
    args = parser.parse_args()
    if args.mode == 'viscosity':
        for reynolds, collision, wavelength in product((100, 200), ('regularized', 'bgk'), (8, 32)):
            print(reynolds, collision, wavelength, effective_viscosity(reynolds, collision, wavelength))
    elif not args.directory:
        parser.error('an output/input directory is required')
    elif args.mode == 'report':
        for path in sorted(args.directory.glob('*.npz')):
            if not path.name.endswith('.part.npz'):
                print(summarize(path))
    else:
        if args.workers < 1 or args.duration < 5 or not np.isfinite(args.factor) or args.factor <= 0:
            parser.error('use a positive worker count and finite height factor, and duration >= 5')
        if args.mode == 'vehicle' and args.collision == 'bgk':
            parser.error('vehicle controls use the production regularized collision')
        if args.mode == 'confined' and args.factor != 1:
            parser.error('the confined channel height is fixed by the reference geometry')
        args.directory.mkdir(exist_ok=True, parents=True)
        if any(args.directory.glob('*.npz')):
            parser.error('choose an empty output directory; existing control records will not be overwritten')
        collisions = ('regularized', 'bgk') if args.collision == 'both' else (args.collision,)
        points = (product((100,200) if args.mode=='cylinder' else (100,), collisions, (0.,), (0,), (args.factor,))
                  if args.mode in ('cylinder', 'confined')
                  else product((600,1500), ('regularized',), args.gaps, (0,25), (args.factor,)))
        specs = [(args.directory, args.mode, *point, args.duration) for point in points]
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(run, specs):
                print(name, flush=True)
