"""Generate private, diagnostic-only XLB archives without relabelling their provenance."""

import argparse
import os
from pathlib import Path

import numpy as np
from sim.cfd.run_scenario_v2 import FIELDS
from sim.cfd.scenarios_v2 import SIZES, design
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


def generate(params, refinement=2, frames=160, cadence=.3, collision='bgk', smoke=False, max_blocks=24):
    if refinement<1 or frames<1 or cadence<=0: raise ValueError('invalid sampling configuration')
    case = Case(dx=.025/refinement,angle=params['slant_angle'],clearance=params['ground_clearance'],
                reynolds=params['reynolds_number'],collision=collision)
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
    initial = float(tunnel.diagnostic(tunnel.f)['mass']),np.asarray(tunnel.flux)
    mask = geometry(params,Grid()).T
    samples = {}
    for _ in range(frames):
        stats = tunnel.sample(stride,True)
        stats['pressure_sections'] *= 1.2*scale**2/3
        if not np.isfinite(stats['rho_max']) or not stats['rho_min'] > 0:
            raise FloatingPointError('invalid lattice density')
        rho,vel = tunnel.moments(tunnel.f[:,tunnel.core,:])
        for name,field in zip(FIELDS,(*np.asarray(vel)*scale,(np.asarray(rho)-1)*(1.2*scale**2/3))):
            stats[name] = restrict(field,tunnel.solid[tunnel.core],mask)
        for key,value in stats.items(): samples.setdefault(key,[]).append(value)
    data = {key:np.asarray(value) for key,value in samples.items()}
    return dict(**params,**data,solid_mask=mask.T.astype('f'),dt=interval*case.reference/speed,
                flow_class=np.array(classify(np.column_stack([data['cl'],data['probes']]),interval),dtype='<U10'),
                interval=interval,stationary=stable,stationarity_version=2,warmup_steps=warm,stationarity_samples=history,
                stride=stride,initial_mass=initial[0],initial_flux_in=initial[1][0],initial_flux_out=initial[1][1],
                flux_version=3,dx=case.dx,lattice_speed=case.speed,smagorinsky=0.,smoke=smoke,solver_version=tunnel.version,
                resolution=.05/case.dx,height_factor=1.,outlet_factor=1.,sponge_cells=tunnel.pad,ramp_times=case.ramp,
                sponge_heights=case.sponge/case.reference,min_st=.05,cadence=cadence)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--index',type=int,default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    cli.add_argument('--split',required=True,choices=SIZES)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--frames',type=int,default=160)
    cli.add_argument('--cadence',type=float,default=.3)
    cli.add_argument('--resolution',type=int,choices=(2,4,6,8),default=4)
    cli.add_argument('--max-blocks',type=int,default=24)
    cli.add_argument('--collision',choices=('bgk','kbc'),default='bgk')
    cli.add_argument('--re-per-speed',type=float,default=20.)
    cli.add_argument('--diagnostic-only',action='store_true')
    args = cli.parse_args()
    if not args.diagnostic_only: cli.error('no qualified production range; use --diagnostic-only for deliberate controls')
    if args.index is None or not 0<=args.index<SIZES[args.split]: cli.error('index outside split')
    params = design(args.re_per_speed)[args.split][args.index]
    data = generate(params,args.resolution//2,args.frames,args.cadence,args.collision,max_blocks=args.max_blocks)
    path = args.out/args.split/f'{args.index:04d}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**data)


if __name__ == '__main__': main()
