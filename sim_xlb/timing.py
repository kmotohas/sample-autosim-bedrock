"""Checkpoint preparation and resident-state timing are deliberately separate jobs."""
from dataclasses import asdict
import json
from time import perf_counter

import jax
import numpy as np

from exp.timing_protocol import elapsed, measure, window
from .records import Record
from .run_scenario import production_case
from .tunnel import Case


def prepare(inputs, path, upstream_h):
    (_, _, scalars, dt), sample = window(inputs)
    speed, angle, clearance, reynolds = map(float, scalars)
    case = production_case(angle, clearance, reynolds, upstream_h)
    stride = round(dt * speed / (case.dx * case.speed))
    if stride < 1 or not np.isclose(stride * case.dx * case.speed / speed, dt, rtol=1e-6, atol=0):
        raise ValueError('forecast cadence cannot be represented by this XLB lattice')
    tunnel = Record(case)
    stable, _, _ = tunnel.settle(stride, dt * speed / case.reference, 24)
    if not stable:
        raise ValueError('XLB reference failed stationarity gate')
    tunnel.advance((sample['start'] + 4) * stride)
    np.savez(path, f=np.asarray(tunnel.f), flux=np.asarray(tunnel.flux), steps=tunnel.steps,
             stride=stride, sample=json.dumps(sample), case=json.dumps(asdict(case)), version=tunnel.version)


def benchmark(path, *, dry_run=False):
    begin = perf_counter()
    with np.load(path, allow_pickle=False) as saved:
        tunnel = Record(Case(**json.loads(str(saved['case']))))
        if str(saved['version']) != tunnel.version:
            raise ValueError('checkpoint solver mismatch')
        sample, stride, steps = json.loads(str(saved['sample'])), int(saved['stride']), int(saved['steps'])
        host = (saved['f'], saved['flux'])
        if host[0].shape != tunnel.f.shape or host[1].shape != (2,) or stride < 1 or steps < 4*stride:
            raise ValueError('invalid native XLB state')
    jax.block_until_ready((tunnel.f, tunnel.flux))
    setup = perf_counter()-begin
    state, upload = elapsed(lambda: jax.device_put(host), jax.block_until_ready)
    def rollout():
        return tunnel._advance(state[0], steps, 64*stride, state[1])
    device = jax.devices()[0]
    if dry_run:
        result = jax.block_until_ready(rollout())[0]
        if not np.isfinite(np.asarray(result)).all():
            raise ValueError('nonfinite XLB dry run')
        return dict(dry_run=True, backend=device.platform, lattice_steps=64*stride, window=sample)
    if device.platform != 'gpu':
        raise RuntimeError('GPU required for reported XLB timings')
    record = measure('xlb', 'cuda', sample, setup, upload, rollout, jax.block_until_ready,
                     jax.device_get, device.device_kind)
    return dict(record, lattice_steps=64*stride, solver=tunnel.version)
