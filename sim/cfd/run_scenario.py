"""Generate one reduced-scale wind tunnel trajectory."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .scenarios import scenario
from .solver import DX, HEIGHT, SPEED, Tunnel


def generate(params, frames=40, warmup=3200, stride=60):
    tunnel = Tunnel(params)
    for _ in range(warmup):
        tunnel.step()
    print(f'warmup complete: {warmup} lattice steps', flush=True)
    data = {name: [] for name in ('velocity_x', 'velocity_y', 'cd', 'cl')}
    for frame in range(frames):
        for _ in range(stride):
            drag, lift = tunnel.step()
        density, ux, uy = tunnel.moments()
        if not np.isfinite(density).all() or density.min() <= 0:
            raise FloatingPointError(f'invalid density at frame {frame}')
        for name, value in zip(data, (ux*params['inflow_speed']/SPEED, uy*params['inflow_speed']/SPEED, drag, lift)):
            data[name].append(value)
        if (frame+1) % 10 == 0:
            print(f'saved frame {frame+1}/{frames}', flush=True)
    return {**{key: np.asarray(value, np.float32) for key, value in data.items()},
            **params, 'solid_mask': tunnel.solid, 'dt': stride*DX*SPEED/params['inflow_speed']}


def strouhal(lift, dt, speed):
    centered = lift - np.mean(lift)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(lift))))
    peak = int(np.argmax(spectrum[1:])+1)
    if peak < 2 or peak == len(spectrum)-1 or spectrum[peak] < 1e-6:
        return None
    return peak/(len(lift)*dt)*HEIGHT*DX/speed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=os.getenv('AWS_BATCH_JOB_ARRAY_INDEX'))
    parser.add_argument('--n-scenarios', type=int, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.index is None:
        parser.error('--index or AWS_BATCH_JOB_ARRAY_INDEX required')
    params = scenario(args.index, args.n_scenarios, args.seed)
    start = perf_counter()
    print(f'scenario {args.index}: {params}', flush=True)
    data = generate(params)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    summary = dict(index=args.index, n_scenarios=args.n_scenarios, seed=args.seed, params=params,
                   wall_seconds=perf_counter()-start, mean_cd=float(data['cd'].mean()),
                   strouhal=strouhal(data['cl'], data['dt'], params['inflow_speed']))
    args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
