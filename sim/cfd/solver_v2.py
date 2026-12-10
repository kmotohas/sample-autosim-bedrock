"""Regularized D2Q9 moving-road tunnel; lengths are metres at cell centres."""

from dataclasses import dataclass
import numpy as np

from .solver import CX, CY, Tunnel, equilibrium

HEIGHT, LENGTH, FRONT, NOSE, SLANT = .6, 1.8, 1.2, .35, .5
SECTIONS = FRONT + LENGTH + HEIGHT * np.array([.5, 1., 2.])


@dataclass(frozen=True)
class Grid:
    """Smagorinsky coefficient zero selects the molecular-viscosity reference."""

    resolution: float = 2.
    speed: float = .054
    height_factor: float = 1.
    outlet_factor: float = 1.
    smagorinsky: float = 0.

    def __post_init__(self):
        if not np.isfinite(self.smagorinsky) or self.smagorinsky < 0:
            raise ValueError('Smagorinsky coefficient must be finite and nonnegative')

    @property
    def dx(self):
        return .05 / self.resolution

    @property
    def shape(self):
        length = FRONT + LENGTH + (6.4 - FRONT - LENGTH) * self.outlet_factor
        return round(2.4 * self.height_factor / self.dx), round(length / self.dx)


def geometry(params, grid):
    row, col = (np.indices(grid.shape) + .5) * grid.dx
    along, above = col - FRONT, row - params['ground_clearance']
    nose = np.sqrt(1 - np.clip((along - NOSE) / NOSE, -1, 0)**2)
    roof = HEIGHT - np.maximum(0., along - LENGTH + SLANT)*np.tan(np.deg2rad(params['slant_angle']))
    return ((along >= 0) & (along < LENGTH) & (above <= roof) &
            (np.abs(above - HEIGHT/2) <= HEIGHT/2*nose))


class PhysicalTunnel(Tunnel):
    def __init__(self, params, grid):
        self.grid, self.speed, self.height = grid, grid.speed, HEIGHT/grid.dx
        self.smagorinsky = grid.smagorinsky
        self.solid = geometry(params, grid)
        self.relaxation = 1 / (.5 + 3*self.speed*LENGTH/grid.dx/params['reynolds_number'])
        self.rho = np.ones(grid.shape, np.float32)
        self.f = equilibrium(self.rho, self.speed*(~self.solid).astype(np.float32), 0.)
        self.links = [np.where(~self.solid & np.roll(self.solid, (-dy, -dx), (0, 1)))
                      for dx, dy in zip(CX, CY)]
        self.inlet = equilibrium(1., self.speed, 0.)
        self.flux_in = self.flux_out = 0.

    def boundaries(self):
        """Integrated lattice masses: periodic seam transport plus each reservoir reset."""
        left, right = self.f[:, :, 0], self.f[:, :, -1]
        seam = (left[[1, 5, 8]].sum(dtype='d') - left[5, 0]
                - right[[3, 6, 7]].sum(dtype='d') + right[6, 0])
        left_before, right_before = left.sum(dtype='d'), right.sum(dtype='d')
        super().boundaries()
        self.flux_in += seam + left.sum(dtype='d') - left_before
        self.flux_out += seam - right.sum(dtype='d') + right_before

    def measure(self, physical_speed, clearance):
        rho, ux, uy = self.moments()
        if not np.isfinite(rho).all() or rho.min() <= 0:
            raise FloatingPointError('invalid lattice density')
        scale = physical_speed/self.speed
        pressure = (1.2/3*scale**2)*(rho-1.)
        pressure[self.solid] = 0.
        cols = SECTIONS/self.grid.dx - .5
        row = (clearance+HEIGHT/2)/self.grid.dx - .5
        base = cols.astype(int)
        fraction = cols-base
        profiles = ((1-fraction)*ux[:, base] + fraction*ux[:, base+1])/self.speed
        vertical = ((1-fraction)*uy[:, base] + fraction*uy[:, base+1])/self.speed
        probes = vertical[int(row)]*(1-row%1) + vertical[int(row)+1]*(row%1)
        stats = dict(probes=probes, profiles=profiles.T, mach=np.hypot(ux, uy).max()*np.sqrt(3),
                     rho_min=rho.min(), rho_max=rho.max(), mass=rho[~self.solid].sum(dtype='d'),
                     flux_in=self.flux_in, flux_out=self.flux_out)
        return (ux*scale, uy*scale, pressure), stats
