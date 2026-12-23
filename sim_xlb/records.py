"""Common physical sampling for qualification and diagnostic scenario archives."""

from functools import partial

import jax
import jax.numpy as jp
import numpy as np

from sim.cfd.signals_v2 import peak, stationary
from .tunnel import Tunnel


class Record(Tunnel):
    @partial(jax.jit, static_argnums=0)
    def diagnostic(self, populations):
        case = self.case
        rho, velocity = self.moments(populations)
        if case.kind == 'vehicle':
            positions = case.front+1.8+case.reference*np.array([.5,1.,2.])
            level = case.clearance+.3
        else:
            positions = case.center[0]+case.reference*np.array([1.5,2.,3.])
            level = case.center[1]
        cols = positions/case.dx+self.pad-.5
        rows = level/case.dx-.5
        base, row = cols.astype(int), int(rows)
        profiles = ((1-cols%1)[None,:,None]*velocity[:,base,:]+(cols%1)[None,:,None]*velocity[:,base+1,:])/case.speed
        probes = profiles[1,:,row]*(1-rows%1)+profiles[1,:,row+1]*(rows%1)
        fluid = ~self.solid[self.core]
        core = rho[self.core]
        sections = np.floor(np.array([.1,.35,.65,.9])*core.shape[0]).astype(int)
        sections_rho = jp.sum(core[sections]*fluid[sections],1,dtype=jp.float64)/jp.sum(fluid[sections],1)
        return dict(probes=probes,profiles=profiles[0],mach=jp.sqrt(3*jp.sum(velocity**2,0)).max(),
                    rho_min=rho.min(),rho_max=rho.max(),mass=jp.sum(core*fluid,dtype=jp.float64),
                    total_mass=jp.sum(rho*(~self.solid),dtype=jp.float64), pressure_sections=sections_rho-1,
                    inlet_u_over_U=velocity[0,self.core.start].mean()/case.speed)

    def sample(self, stride, full=False):
        forces = np.asarray(self.advance(stride))
        stats = self.diagnostic(self.f)
        if full:
            stats = {key:np.array(value,copy=True) for key,value in stats.items()}
            stats.update(cd=forces[0],cl=forces[1],flux_in=float(self.flux[0]),flux_out=float(self.flux[1]))
            return stats
        return np.r_[forces,np.asarray(stats['probes'])]

    def settle(self, stride, interval, max_blocks):
        case = self.case
        warm = int(np.ceil(10*case.length/(case.dx*case.speed)))
        self.advance(warm)
        history, width = [], max(12,round(3/(.2*interval)))
        for _ in range(max_blocks):
            history.extend(self.sample(stride) for _ in range(width))
            signals = np.array(history[-3*width:])[:,1:]
            freq = peak(signals[:,np.argmax(signals.std(axis=0))],interval)[0]
            if np.isfinite(freq) and freq >= .05:
                width = max(12,round(3/(freq*interval)))
            elif signals.std(axis=0).max() >= .001:
                width = min(2*width,round(3/(.05*interval)))
                continue
            if stationary(history,width):
                return True, warm, len(history)
        return False, warm, len(history)


def trace(case, cycles=30):
    tunnel = Record(case)
    stride = max(1,round(.2*case.reference/(case.dx*case.speed)))
    interval = stride*case.dx*case.speed/case.reference
    if case.kind == 'cylinder':
        perturb = .001*case.speed*np.exp(-((tunnel.x[:,None]-case.center[0]-case.reference)/case.reference)**2
                                          -((tunnel.y[None,:]-case.center[1])/case.reference)**2)
        tunnel.f = tunnel.equilibrium(1.,0.,perturb.astype('f'))
    stable,warm,history = tunnel.settle(stride,interval,24)
    values = np.array([tunnel.sample(stride) for _ in range(int(np.ceil(cycles/(.05*interval)))+1)])
    if not np.isfinite(values).all():
        raise ValueError('nonfinite record')
    peaks = [peak(series,interval) for series in values[:,1:].T]
    frequencies, powers = np.array(peaks).T
    return dict(st=float(frequencies[0]),cd=float(values[:,0].mean()),cl=float(values[:,1].std()),
                cd_range=[float(values[:,0].min()),float(values[:,0].max())],
                cl_range=[float(values[:,1].min()),float(values[:,1].max())],stationary=stable,
                frequencies=frequencies.tolist(),powers=powers.tolist(),samples=len(values),
                cycles=float(np.min(frequencies)*(len(values)-1)*interval),warmup=warm,stationarity_samples=history,
                stride=stride,steps=tunnel.steps)
