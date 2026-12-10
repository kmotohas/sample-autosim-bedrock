"""GPU array child = one collision/benchmark; aggregate after every child finishes."""

import argparse
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from .records import trace
from .tunnel import Case, Tunnel


QU = {100:(.1649,1.317,.2224),200:(.1958,1.316,.4678)}
CASES = [(collision,kind,args) for collision in ('bgk','kbc') for kind,args in
         ([('cylinder',args) for args in product(QU,(40,80),(.05,.025))]+[('dfg',()),('shear',())]+
          [('pulse',args) for args in product(('inlet','outlet'),(False,True))])]


def shear(collision):
    case = Case(kind='periodic',dx=1.,height=32.,length=8.,sponge=0.,reynolds=8.,reference=8.,collision=collision)
    tunnel = Tunnel(case)
    wave = np.sin(2*np.pi*tunnel.y/case.height).astype('f')
    tunnel.f = tunnel.equilibrium(1.,.005*wave,0.)
    def amplitude():
        velocity = np.asarray(tunnel.moments(tunnel.f)[1][0],dtype=float)
        return np.mean(velocity*wave)
    tunnel.advance(20)
    initial = amplitude()
    tunnel.advance(400)
    observed = -np.log(amplitude()/initial)/(400*(2*np.pi/case.height)**2)
    return dict(observed=observed,expected=case.viscosity,passed=bool(abs(observed/case.viscosity-1)<.02))


def pulse(collision,side,padded):
    case = Case(kind='empty',reynolds=200.,dx=.05/1.5,sponge=1.2 if padded else 0.,ramp=0.,collision=collision)
    sound, direction = 1/np.sqrt(3), 1 if side=='outlet' else -1
    traces = []
    for amplitude in (0.,.001):
        tunnel = Tunnel(case)
        face = tunnel.core.stop if direction==1 else tunnel.core.start
        height = case.reference/case.dx
        probe = round(face-direction*2*height)
        perturbation = amplitude*np.exp(-.5*((np.arange(len(tunnel.x))+.5-face+direction*4*height)/(.3*height))**2)
        perturbation = perturbation[:,None].astype('f')
        tunnel.f = tunnel.equilibrium(1+perturbation,case.speed+direction*sound*perturbation,0.)
        signal = []
        for _ in range(round(12*height/(sound-case.speed))):
            tunnel.advance(1)
            populations = np.asarray(tunnel.f[:,probe,len(tunnel.y)//2],dtype=float)
            signal.append((populations.sum(),populations@tunnel.directions[:,0]/populations.sum()))
        traces.append(np.array(signal))
    density,velocity = (traces[1]-traces[0]).T
    time = (np.arange(len(density))+1)*sound/height
    incident = abs(sound*density+direction*velocity)[(time>1)&(time<3.5)].max()
    returned = abs(sound*density-direction*velocity)[time>3.5].max()
    return dict(return_over_incident=float(returned/incident))


def evaluate(index):
    collision,kind,args = CASES[index]
    if kind == 'shear':
        result = shear(collision)
    elif kind == 'pulse':
        result = pulse(collision,*args)
    elif kind == 'dfg':
        result = trace(Case(dx=.1/80,length=2.2,height=.41,reference=.1,center=(.2,.2),sponge=0.,
                            reynolds=100.,kind=kind,collision=collision))
        expected = np.array([.30188,3.1569,3.2200,-1.0206,.9859])
        measured = np.array([result['st'],*result['cd_range'],*result['cl_range']])
        result['passed'] = bool(result['stationary'] and np.all(abs(measured/expected-1)<=[.01,.02,.02,.02,.02]))
    else:
        reynolds,diameter,blockage = args
        result = trace(Case(dx=1/diameter,length=32.,height=1/blockage,reference=1.,center=(8.,.5/blockage),
                            sponge=2.,reynolds=reynolds,kind=kind,collision=collision))
        measured = np.array([result[key] for key in ('st','cd','cl')])
        result['passed'] = bool(result['stationary'] and np.all(abs(measured/QU[reynolds]-1)<=[.02,.03,.05]))
    return dict(index=index,collision=collision,kind=kind,args=args,**result)


def write(path,row):
    def clean(value):
        if isinstance(value,dict): return {key:clean(item) for key,item in value.items()}
        if isinstance(value,(tuple,list)): return [clean(item) for item in value]
        return None if isinstance(value,float) and not np.isfinite(value) else value
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(row),allow_nan=False,indent=2)+'\n')


def parser(count):
    cli = argparse.ArgumentParser()
    cli.add_argument('--index',type=int,choices=range(count),default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.index is None: cli.error('supply --index or AWS_BATCH_JOB_ARRAY_INDEX')
    return args


if __name__ == '__main__':
    args = parser(len(CASES))
    write(args.out/f'{args.index:04d}.json',evaluate(args.index))
