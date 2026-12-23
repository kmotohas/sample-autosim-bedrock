"""D2Q9 regularized lattice Boltzmann solver, lengths in cells."""

import numpy as np


NX, NY = 128, 48
DX = 0.05
SPEED = 0.054
LENGTH, HEIGHT = 36, 12
CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
OPP = (0, 3, 4, 1, 2, 7, 8, 5, 6)
WEIGHTS = np.array([4/9] + [1/9]*4 + [1/36]*4, np.float32)[:, None, None]
EX = np.array(CX, np.float32)[:, None, None]
EY = np.array(CY, np.float32)[:, None, None]
QXX, QYY, QXY = EX**2 - 1/3, EY**2 - 1/3, EX*EY


def geometry(params):
    row, col = np.indices((NY, NX), dtype=np.float32) + 0.5
    along = col - 24
    above = row - params['ground_clearance'] / DX
    nose = np.sqrt(np.maximum(0, 1 - np.clip((along-7)/7, -1, 0)**2))
    roof = HEIGHT - np.maximum(0, along-(LENGTH-10))*np.tan(np.deg2rad(params['slant_angle']))
    return ((along >= 0) & (along < LENGTH) & (above >= 0) & (above <= roof)
            & (np.abs(above-HEIGHT/2) <= HEIGHT/2*nose))


def equilibrium(rho, ux, uy):
    projection = 3*(EX*ux + EY*uy)
    return WEIGHTS*rho*(1 + projection + 0.5*projection**2 - 1.5*(ux**2 + uy**2))


class Tunnel:
    speed = SPEED
    height = HEIGHT

    @property
    def drive(self):
        return self.speed

    @property
    def inlet_speed(self):
        return self.drive

    def __init__(self, params):
        self.solid = geometry(params)
        self.relaxation = 1 / (0.5 + 3*SPEED*LENGTH/params['reynolds_number'])
        self.rho = np.ones((NY, NX), np.float32)
        self.f = equilibrium(self.rho, SPEED*(~self.solid).astype(np.float32), 0.)
        self.links = [np.where(~self.solid & np.roll(self.solid, (-dy, -dx), (0, 1)))
                      for dx, dy in zip(CX, CY)]
        self.inlet = equilibrium(1., SPEED, 0.)

    def moments(self):
        pop = self.f
        rho = pop.sum(axis=0)
        ux = (pop[1]-pop[3]+pop[5]-pop[6]-pop[7]+pop[8])/rho
        uy = (pop[2]-pop[4]+pop[5]+pop[6]-pop[7]-pop[8])/rho
        ux[self.solid] = uy[self.solid] = 0
        return rho, ux, uy

    def step(self):
        rho, ux, uy = self.moments()
        local_eq = equilibrium(rho, ux, uy)
        noneq = self.f - local_eq
        diagonals = noneq[5]+noneq[6]+noneq[7]+noneq[8]
        pxx, pyy = diagonals+noneq[1]+noneq[3], diagonals+noneq[2]+noneq[4]
        pxy = noneq[5]-noneq[6]+noneq[7]-noneq[8]
        omega = self.relaxation
        if getattr(self, 'smagorinsky', 0.):
            stress = np.sqrt(2*(pxx**2 + pyy**2 + 2*pxy**2))
            tau = 1/omega
            omega = 2/(tau + np.sqrt(tau**2 + 18*self.smagorinsky**2*stress/rho))
        if getattr(self, 'collision', 'regularized') == 'bgk':
            post = local_eq + (1-omega)*noneq
        else:
            post = local_eq + (4.5*(1-omega))*WEIGHTS*(QXX*pxx + QYY*pyy + 2*QXY*pxy)
        drag = lift = 0.
        for direction, (dx, dy) in enumerate(zip(CX, CY)):
            self.f[direction] = np.roll(post[direction], (dy, dx), (0, 1))
            if dy == 1:
                if getattr(self, 'fixed_walls', False):
                    self.f[direction, 0] = post[OPP[direction], 0]
                elif getattr(self, 'slip_floor', False):
                    reflected = next(idx for idx in range(9) if CX[idx]==dx and CY[idx]==-1)
                    self.f[direction, 0] = np.roll(post[reflected, 0], dx)
                else:
                    self.f[direction, 0] = post[OPP[direction], 0] + 6*WEIGHTS[direction,0,0]*rho[0]*dx*self.drive
            if dy == -1:
                if getattr(self, 'fixed_walls', False):
                    self.f[direction, -1] = post[OPP[direction], -1]
                else:
                    reflected = next(idx for idx in range(9) if CX[idx]==dx and CY[idx]==1)
                    self.f[direction, -1] = np.roll(post[reflected, -1], dx)
        for direction, (rows, cols) in enumerate(self.links[1:], 1):
            incident = post[direction, rows, cols]
            self.f[OPP[direction], rows, cols] = incident
            exchange = 2*incident.sum(dtype=np.float64)
            drag += CX[direction]*exchange
            lift += CY[direction]*exchange
        self.boundaries()
        self.f[:, self.solid] = WEIGHTS[:, 0]
        scale = 0.5*self.speed**2*self.height
        return drag/scale, lift/scale

    def boundaries(self):
        """Non-equilibrium extrapolation (Guo et al. 2002) on the open boundaries.

        Inlet: prescribed velocity (U, 0), density from the first interior column.
        Outlet: prescribed density 1 (pressure reference), velocity from the last interior column.
        A zero-gradient copy of all populations at the outlet has no pressure reference: total mass
        then drifts and the flow slowly accelerates until the lattice goes unstable.
        """
        inner, outer = self._column_moments(1), self._column_moments(-2)
        rho_in = inner[0]
        inlet_speed = self.inlet_speed
        self.f[:, :, 0] = (equilibrium(rho_in, inlet_speed, 0.)[:, :, 0]
                           + self.f[:, :, 1] - equilibrium(*inner)[:, :, 0])
        self.f[:, :, -1] = (equilibrium(1., outer[1], outer[2])[:, :, 0]
                            + self.f[:, :, -2] - equilibrium(*outer)[:, :, 0])
        # Corners where the inlet meets the moving road and the ceiling: equilibrium only.
        # The non-equilibrium part copied there from a wall-adjacent cell destabilises high-Re runs.
        for row in (0, -1):
            speed = inlet_speed if np.ndim(inlet_speed) == 0 else inlet_speed[row]
            self.f[:, row, 0] = equilibrium(rho_in[row], speed, 0.)[:, 0, 0]

    def _column_moments(self, col):
        pop = self.f[:, :, col:col + 1] if col >= 0 else self.f[:, :, col:col + 1 or None]
        rho = pop.sum(axis=0)
        ux = (pop[1]-pop[3]+pop[5]-pop[6]-pop[7]+pop[8])/rho
        uy = (pop[2]-pop[4]+pop[5]+pop[6]-pop[7]-pop[8])/rho
        return rho, ux, uy
