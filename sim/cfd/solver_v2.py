"""Regularized D2Q9 moving-road tunnel; lengths are metres at cell centres."""

from dataclasses import dataclass
import numpy as np

from .solver import CX, CY, Tunnel, equilibrium

HEIGHT, LENGTH, FRONT, NOSE, SLANT = .6, 1.8, 1.2, .35, .5
SECTIONS = FRONT + LENGTH + HEIGHT * np.array([.5, 1., 2.])
SOLVER_VERSION = 'd2q9-reg-sponge-v3'


@dataclass(frozen=True)
class Grid:
    """Smagorinsky coefficient zero selects the molecular-viscosity reference."""

    resolution: float = 2.
    speed: float = .020
    height_factor: float = 1.
    outlet_factor: float = 1.
    smagorinsky: float = 0.
    sponge_heights: float = 2.
    ramp_times: float = 5.

    def __post_init__(self):
        if not np.isfinite(self.smagorinsky) or self.smagorinsky < 0:
            raise ValueError('Smagorinsky coefficient must be finite and nonnegative')
        if not all(np.isfinite(value) and value >= 0 for value in (self.sponge_heights, self.ramp_times)):
            raise ValueError('invalid sponge length or ramp time')

    @property
    def solver_version(self):
        return (f'{SOLVER_VERSION}:pad={float(self.sponge_heights)!r}:ramp={float(self.ramp_times)!r}'
                f':Cs={float(self.smagorinsky)!r}')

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
    def __init__(self, params, grid, *, core_mask=None, viscous_length=LENGTH):
        self.grid, self.speed, self.height = grid, grid.speed, HEIGHT/grid.dx
        self.smagorinsky = grid.smagorinsky
        self.pad = round(grid.sponge_heights*self.height)
        self.core = slice(self.pad, self.pad+grid.shape[1])
        self.solid = np.pad(geometry(params, grid) if core_mask is None else core_mask,
                            ((0, 0), (self.pad, self.pad)))
        self.relaxation = 1 / (.5 + 3*self.speed*viscous_length/grid.dx/params['reynolds_number'])
        self.rho = np.ones(self.solid.shape, np.float32)
        self.steps = 0
        self.ramp_steps = round(grid.ramp_times*self.height/self.speed)
        self._drive = 0. if self.ramp_steps else self.speed
        self.f = equilibrium(self.rho, self.drive*(~self.solid).astype(np.float32), 0.)
        self.links = [np.where(~self.solid & np.roll(self.solid, (-dy, -dx), (0, 1)))
                      for dx, dy in zip(CX, CY)]
        self.inlet = equilibrium(1., self.speed, 0.)
        depth = (np.arange(self.pad, dtype='f')+.5)/max(self.pad, 1)
        self.damping = -np.expm1(-18*depth**2/(np.sqrt(3.)*max(self.pad, 1))).astype('f')
        self.flux_in = self.flux_out = 0.

    @property
    def drive(self):
        return self._drive

    def step(self):
        self.steps += 1
        if self.steps <= self.ramp_steps:
            self._drive = self.speed*(.5-.5*np.cos(np.pi*self.steps/self.ramp_steps))
        return super().step()

    def face_flux(self, col):
        """Right-going minus left-going streamed mass across the left face of col."""
        east, west = self.f[:, :, col], self.f[:, :, col-1]
        if getattr(self, 'slip_floor', False):
            return east[[1, 5, 8]].sum(dtype='d') - west[[3, 6, 7]].sum(dtype='d')
        if getattr(self, 'fixed_walls', False):
            return (east[[1, 5, 8]].sum(dtype='d') - east[5, 0] - east[8, -1]
                    - west[[3, 6, 7]].sum(dtype='d') + west[6, 0] + west[7, -1])
        return (east[[1, 5, 8]].sum(dtype='d') - east[5, 0]
                - west[[3, 6, 7]].sum(dtype='d') + west[6, 0])

    def boundaries(self):
        """Budget the scored interior separately from external sponge source terms."""
        if self.pad:
            self.flux_in += self.face_flux(self.core.start)
            self.flux_out += self.face_flux(self.core.stop)
            super().boundaries()
            target = self.inlet if self.steps >= self.ramp_steps else equilibrium(1., self.inlet_speed, 0.)
            for slab, strength in ((self.f[:, :, :self.pad], self.damping[::-1]),
                                   (self.f[:, :, -self.pad:], self.damping)):
                slab += strength*(target-slab)
            return
        left, right = self.f[:, :, 0], self.f[:, :, -1]
        seam = self.face_flux(0)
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
        cols = self.pad + SECTIONS/self.grid.dx - .5
        row = (clearance+HEIGHT/2)/self.grid.dx - .5
        base = cols.astype(int)
        fraction = cols-base
        profiles = ((1-fraction)*ux[:, base] + fraction*ux[:, base+1])/self.speed
        vertical = ((1-fraction)*uy[:, base] + fraction*uy[:, base+1])/self.speed
        probes = vertical[int(row)]*(1-row%1) + vertical[int(row)+1]*(row%1)
        core_rho, fluid = rho[:, self.core], ~self.solid[:, self.core]
        sections = np.floor(np.array([.1, .35, .65, .9])*core_rho.shape[1]).astype(int)
        section_rho = np.array([core_rho[fluid[:, col], col].mean(dtype='d') for col in sections])
        stats = dict(probes=probes, profiles=profiles.T, mach=np.hypot(ux, uy).max()*np.sqrt(3),
                     rho_min=rho.min(), rho_max=rho.max(), mass=core_rho[fluid].sum(dtype='d'),
                     total_mass=rho[~self.solid].sum(dtype='d'), pressure_sections=(section_rho-1)*scale**2*1.2/3,
                     inlet_u_over_U=ux[:, self.core.start].mean()/self.speed,
                     flux_in=self.flux_in, flux_out=self.flux_out)
        return (ux[:, self.core]*scale, uy[:, self.core]*scale, pressure[:, self.core]), stats
