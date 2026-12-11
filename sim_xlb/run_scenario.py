"""Generate KBC trajectories, scoring the original body-relative window."""

import argparse
import os
from pathlib import Path

import numpy as np
from sim.cfd.run_scenario_v2 import FIELDS
from .design import SIZES, design, version
from sim.cfd.signals_v2 import classify
from sim.cfd.solver_v2 import Grid, geometry
from .records import Record
from .tunnel import Case


def restrict(field, solid, coarse_mask):
    """Equal native cell volumes; arithmetic mean over fluid centres, never over solid zeros."""
    nx,ny = coarse_mask.shape
    fx,fy = solid.shape[0]//nx,solid.shape[1]//ny
    if fx<1 or fy<1 or solid.shape != (nx*fx,ny*fy):
        raise ValueError('native grid must tile the interface grid exactly')
    fluid = (~solid).reshape(nx,fx,ny,fy)
    count = fluid.sum((1,3))
    if np.any((count==0)&~coarse_mask):
        raise ValueError('no native fluid in a coarse fluid cell')
    total = (field.reshape(nx,fx,ny,fy)*fluid).sum((1,3),dtype=float)
    return np.where(coarse_mask,0.,total/np.maximum(1,count)).T.astype('f')


def production_case(angle, clearance, reynolds, upstream_h, refinement=2):
    version(upstream_h)
    front = .6*upstream_h
    return Case(dx=.025/refinement,angle=angle,clearance=clearance,reynolds=reynolds,
                front=front,length=front+5.2,height=5.,collision='kbc')


def generate(params, refinement=2, frames=160, cadence=.25, smoke=False, max_blocks=24, upstream_h=16):
    if refinement<1 or frames<1 or cadence<=0: raise ValueError('invalid sampling configuration')
    case = production_case(params['slant_angle'],params['ground_clearance'],params['reynolds_number'],upstream_h,refinement)
    if not smoke and params['design_version'] != version(upstream_h):
        raise ValueError('upstream distance does not match design')
    tunnel = Record(case)
    speed = params['inflow_speed']
    scale = speed/case.speed
    stride = 1 if smoke else max(1,round(cadence*case.reference/(case.speed*case.dx)))
    interval = stride*case.speed*case.dx/case.reference
    if smoke:
        tunnel.advance(2)
        stable,warm,history = False,2,0
    else:
        stable,warm,history = tunnel.settle(stride,interval,max_blocks)
        if not stable:
            raise RuntimeError('stationarity gate failed; no production trajectory')
    initial = float(tunnel.diagnostic(tunnel.f)['mass']),np.asarray(tunnel.flux)
    mask = geometry(params,Grid()).T
    start = tunnel.core.start+round((case.front-1.2)/case.dx)
    window = (slice(start,start+256*refinement), slice(0,96*refinement))
    samples = {}
    for _ in range(frames):
        stats = tunnel.sample(stride,True)
        stats['pressure_sections'] *= 1.2*scale**2/3
        if not np.isfinite(stats['rho_max']) or not stats['rho_min'] > 0:
            raise FloatingPointError('invalid lattice density')
        rho,vel = tunnel.moments(tunnel.f[(slice(None),*window)])
        for name,field in zip(FIELDS,(*np.asarray(vel)*scale,(np.asarray(rho)-1)*(1.2*scale**2/3))):
            stats[name] = restrict(field,tunnel.solid[window],mask)
        for key,value in stats.items(): samples.setdefault(key,[]).append(value)
    data = {key:np.asarray(value) for key,value in samples.items()}
    return dict(**params,**data,solid_mask=mask.T.astype('f'),dt=interval*case.reference/speed,
                flow_class=np.array(classify(np.column_stack([data['cl'],data['probes']]),interval),dtype='<U10'),
                interval=interval,stationary=stable,stationarity_version=2,warmup_steps=warm,stationarity_samples=history,
                stride=stride,initial_mass=initial[0],initial_flux_in=initial[1][0],initial_flux_out=initial[1][1],
                flux_version=3,dx=case.dx,lattice_speed=case.speed,smagorinsky=0.,smoke=smoke,solver_version=tunnel.version,
                resolution=.05/case.dx,height_factor=case.height/2.4,outlet_factor=1.,upstream_h=upstream_h,
                tunnel_height=case.height,tunnel_length=case.length,crop_x0=case.front-1.2,
                sponge_cells=tunnel.pad,ramp_times=case.ramp,
                sponge_heights=case.sponge/case.reference,min_st=.05,cadence=cadence)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--index',type=int,default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    cli.add_argument('--split',required=True,choices=SIZES)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--upstream-h',type=int,choices=(2,8,16),default=os.getenv('UPSTREAM_H','16'))
    cli.add_argument('--collision',choices=('kbc',),default='kbc')
    args = cli.parse_args()
    if args.index is None or not 0<=args.index<SIZES[args.split]: cli.error('index outside split')
    params = design(args.upstream_h)[args.split][args.index]
    data = generate(params,upstream_h=args.upstream_h)
    path = args.out/args.split/f'{args.index:04d}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**data)


if __name__ == '__main__': main()
