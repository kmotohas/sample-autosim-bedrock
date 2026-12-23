"""Restart D2Q9 from volume-averaged observations; interpolate in physical time."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from data import H, SCALARS, inputs
from baselines.run import write

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'sim'))
from cfd.solver import EX, EY, QXX, QXY, QYY, WEIGHTS, equilibrium
from cfd.solver_v2 import Grid, PhysicalTunnel


class WindowTunnel(PhysicalTunnel):
    """Keep the observed state on the inlet and top cuts, and pressure at outflow."""

    def boundaries(self):
        rho, ux, uy = self._column_moments(-2)
        self.f[:, :, -1:] = (equilibrium(self.outlet_rho, ux, uy) + self.f[:, :, -2:-1]
                              - equilibrium(rho, ux, uy))
        self.f[:, :, 0] = self.left
        self.f[:, -1, :] = self.top


class CoarseLBM:
    def __init__(self, variant='eq', resolution=1.):
        if variant not in ('eq', 'neq'):
            raise ValueError('unknown restart variant')
        self.variant, self.grid = variant, Grid(resolution=resolution, sponge_heights=0., ramp_times=0.)

    def rollout(self, history, mask, scalars, dt, horizon=H):
        height, width = self.grid.shape
        if mask.shape != (2 * height, 2 * width):
            raise ValueError('expected a fine grid at twice the coarse resolution')
        scale = scalars[0] / self.grid.speed
        stride = dt * scale / self.grid.dx
        if not np.isfinite(stride) or stride <= 0:
            raise ValueError('invalid physical time interval')
        fluid = ~mask.astype(bool)
        counts = fluid.reshape(height, 2, width, 2).sum((1, 3))
        tunnel = WindowTunnel(dict(zip(SCALARS, scalars)), self.grid, core_mask=counts <= 2)
        fields = (history.astype('f4') * fluid[None, ..., None]).reshape(4, height, 2, width, 2, 3).sum((2, 4)) / np.maximum(counts[..., None], 1)
        fields[:, tunnel.solid] = 0
        ux, uy, pressure = fields.astype('f4').transpose(3, 0, 1, 2)
        populations = [equilibrium(1 + pres / (.4 * scale**2), vx/scale, vy/scale)
                       for vx, vy, pres in zip(ux, uy, pressure)]
        tunnel.f = populations[-1].copy()
        tunnel.left = tunnel.f[:, :, 0].copy()
        tunnel.top = tunnel.f[:, -1, :].copy()
        tunnel.outlet_rho = tunnel.f[:, :, -1:].sum(axis=0)
        if self.variant == 'neq':
            # f^(1) = -tau (d_t + c_i.grad) f_eq, projected onto second moments.
            older, middle, previous, latest = populations
            deriv = (11*latest - 18*previous + 9*middle - 2*older) / (6*stride)
            deriv += EX*np.gradient(latest, axis=2) + EY*np.gradient(latest, axis=1)
            stress = -deriv/tunnel.relaxation
            tunnel.f += 4.5*WEIGHTS*(QXX*(EX**2*stress).sum(0) + QYY*(EY**2*stress).sum(0)
                                      + 2*QXY*(EX*EY*stress).sum(0))
            tunnel.f[:, tunnel.solid] = WEIGHTS[:, 0]
        coords = (np.indices(mask.shape, dtype='f4') + .5)/2 - .5
        def velocity():
            return np.stack(tunnel.moments()[1:]) * scale
        current = 0
        before = after = velocity()
        for saved in range(1, horizon + 1):
            target = saved * stride
            while current < np.ceil(target):
                before = after
                tunnel.step()
                after = velocity()
                current += 1
            coarse = after + (current-target)*(before-after)
            fine = np.stack([map_coordinates(component, coords, order=1, mode='nearest') for component in coarse], axis=-1)
            fine[~fluid] = 0
            yield fine

    def predict(self, *args):
        return np.stack(list(self.rollout(*args)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['eq', 'neq'], default='eq')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-label', default='default')
    args = parser.parse_args()
    with inputs(args.input) as data:
        write(CoarseLBM(args.variant), data, args.out, dict(method='coarse_lbm_'+args.variant, run_label=args.run_label,
                                                          seed=0, versions=dict(interface=2, numpy=np.__version__)))
