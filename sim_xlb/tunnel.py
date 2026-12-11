"""Cell-centred physical geometry; XLB/JAX D2Q9 populations ordered (q,x,y)."""

from dataclasses import dataclass
from functools import partial
from importlib.metadata import version

import jax
import jax.numpy as jp
import numpy as np
import xlb
from xlb.operator.collision import BGK, KBC
from xlb.operator.equilibrium import QuadraticEquilibrium
from xlb.operator.stream import Stream
from xlb.velocity_set import D2Q9

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_default_matmul_precision', 'highest')


@dataclass(frozen=True)
class Case:
    dx: float = .0125
    length: float = 6.4
    height: float = 2.4
    speed: float = .02
    reynolds: float = 600.
    kind: str = 'vehicle'
    reference: float = .6
    clearance: float = .25
    angle: float = 0.
    center: tuple = (0., 0.)
    sponge: float = 1.2
    ramp: float = 5.
    collision: str = 'bgk'
    lateral_freestream: bool = False
    front: float = 1.2

    @property
    def viscosity(self):
        length = 1.8 if self.moving_road else self.reference
        return self.speed * length / (self.dx * self.reynolds)

    @property
    def moving_road(self):
        return self.kind in ('vehicle','empty')


def surface(case, xpos, ypos):
    """Signed implicit function (metres), exact zero contour; ellipse is not Euclidean distance."""
    if case.kind in ('cylinder', 'dfg'):
        return np.hypot(xpos-case.center[0], ypos-case.center[1])-case.reference/2
    if case.kind != 'vehicle':
        return np.ones(np.broadcast_shapes(xpos.shape, ypos.shape))
    along, above = xpos-case.front, ypos-case.clearance
    nose = .3*(np.hypot(np.minimum(along-.35, 0.)/.35, (above-.3)/.3)-1.)
    roof = .6-np.maximum(0., along-1.3)*np.tan(np.deg2rad(case.angle))
    return np.maximum(np.maximum(nose, above-roof), along-1.8)


class Tunnel:
    def __init__(self, case):
        self.case = case
        self.pad = round(case.sponge/case.dx)
        self.core = slice(self.pad, self.pad+round(case.length/case.dx))
        nx, ny = self.core.stop+self.pad, round(case.height/case.dx)
        self.x = (np.arange(nx)+.5-self.pad)*case.dx
        self.y = (np.arange(ny)+.5)*case.dx
        self.solid = surface(case, self.x[:, None], self.y[None, :]) <= 0
        policy, backend = xlb.PrecisionPolicy.FP32FP32, xlb.ComputeBackend.JAX
        velocity = D2Q9(policy, backend)
        xlb.init(velocity, backend, policy)
        self.directions = np.asarray(velocity.c).astype(int).T
        self.weights = np.asarray(velocity.w).ravel()
        self.eq = QuadraticEquilibrium().jax_implementation
        self.collide = {'bgk': BGK, 'kbc': KBC}[case.collision]().jax_implementation
        self.stream = Stream().jax_implementation
        self.version = f'xlb-{version("xlb")}-{case.collision}-bouzidi'
        self.links = []
        directions = list(map(tuple, self.directions))
        for cx, cy in directions:
            opposite = directions.index((-cx, -cy))
            reflect = directions.index((cx, -cy))
            ix, iy = np.where(~self.solid & np.roll(self.solid, (-cx,-cy), (0,1)))
            low, high = np.zeros(len(ix)), np.ones(len(ix))
            for _ in range(24):
                mid = (low+high)/2
                inside = surface(case, self.x[ix]+cx*case.dx*mid, self.y[iy]+cy*case.dx*mid) <= 0
                low, high = np.where(inside, low, mid), np.where(inside, mid, high)
            self.links.append((opposite, reflect, ix, iy, jp.asarray((low+high)/2, jp.float32)))
        depth = np.maximum(np.maximum(self.pad-np.arange(nx)-.5, np.arange(nx)-self.core.stop+.5), 0.)
        self.damping = jp.asarray(-np.expm1(-18*depth**2/(np.sqrt(3)*max(1,self.pad)**3)), jp.float32)
        self.profile = jp.ones(ny, jp.float32)
        if case.kind == 'dfg':
            self.profile = jp.asarray(6*self.y*(case.height-self.y)/case.height**2, jp.float32)
        self.rest = self.equilibrium(1., 0., 0.)
        self.f = self.equilibrium(1., self.profile*case.speed*(not case.ramp), 0.)
        self.steps = 0
        self.flux = jp.zeros(2, jp.float64)

    def equilibrium(self, rho, ux, uy):
        zeros = jp.zeros(self.solid.shape, jp.float32)
        return self.eq(zeros+rho, jp.stack((zeros+ux, zeros+uy)).astype(jp.float32)).astype(jp.float32)

    def moments(self, populations):
        rho = populations.sum(0)
        vel = jp.einsum('qd,qxy->dxy', jp.asarray(self.directions, jp.float32), populations)/rho
        return rho, vel

    def _step(self, previous, step):
        case = self.case
        rho, vel = self.moments(previous)
        post = self.collide(previous, self.eq(rho, vel), jp.float32(1/(.5+3*case.viscosity)))
        streamed = self.stream(post)
        drive = jp.float32(case.speed)*(.5-.5*jp.cos(jp.pi*jp.minimum(1., (step+1)/max(1,round(case.ramp*case.reference/case.dx/case.speed))))).astype(jp.float32)
        force = jp.zeros(2, jp.float64)
        flux = jp.zeros(2, jp.float64)
        for index, (cx,cy) in enumerate(self.directions):
            opposite, reflect, ix, iy, distance = self.links[index]
            if len(ix):
                outgoing = post[index,ix,iy]
                fraction = 2*distance
                returned = jp.where(distance < .5, fraction*outgoing+(1-fraction)*post[index,ix-cx,iy-cy],
                                    (outgoing+(fraction-1)*post[opposite,ix,iy])/jp.maximum(fraction,1.))
                streamed = streamed.at[opposite,ix,iy].set(returned)
                force += jp.asarray([cx,cy])*(outgoing+returned).sum(dtype=jp.float64)
            if case.kind == 'periodic':
                continue
            if cy:
                wall = 0 if cy < 0 else -1
                fixed = case.kind == 'dfg' or case.lateral_freestream or (case.moving_road and wall == 0)
                if fixed:
                    speed = drive if case.moving_road or case.lateral_freestream else 0.
                    streamed = streamed.at[opposite,:,wall].set(post[index,:,wall]-6*self.weights[index]*rho[:,wall]*cx*speed)
                else:
                    streamed = streamed.at[reflect,:,wall].set(jp.roll(post[index,:,wall],cx))
            if cx and self.pad:
                faces = jp.asarray([self.core.start,self.core.stop])-(cx>0)
                crossing = post[index,faces,:]
                if cy and (case.kind == 'dfg' or case.lateral_freestream):
                    crossing = crossing[:,1:] if cy < 0 else crossing[:,:-1]
                elif cy < 0 and case.moving_road:
                    crossing = crossing[:,1:]
                flux += cx*crossing.sum(axis=1,dtype=jp.float64)
        if case.kind != 'periodic':
            target = self.equilibrium(1., drive*self.profile, 0.)
            inner_rho,inner_vel = self.moments(streamed[:,[1,-2],:])
            non_eq = streamed[:,[1,-2],:]-self.eq(inner_rho,inner_vel)
            boundary_vel = inner_vel.at[0,0,:].set(drive*self.profile).at[1,0,:].set(0.)
            boundary_eq = self.eq(inner_rho.at[1,:].set(1.),boundary_vel)
            boundary = boundary_eq+non_eq.at[:,:,[0,-1]].set(0.)
            streamed = streamed.at[:,[0,-1],:].set(boundary)
            streamed += self.damping[None,:,None]*(target-streamed)
        return jp.where(self.solid[None],self.rest,streamed), force*(2*case.dx/(case.reference*case.speed**2)), flux

    @partial(jax.jit, static_argnums=0)
    def _advance(self, populations, start, count, flux):
        def body(offset, state):
            updated, forces, current = self._step(state[0],start+offset)
            return updated, forces, state[2]+current
        return jax.lax.fori_loop(0,count,body,(populations,jp.zeros(2,jp.float64),flux))

    def advance(self, count):
        self.f, forces, self.flux = self._advance(self.f,self.steps,count,self.flux)
        self.steps += count
        return forces
