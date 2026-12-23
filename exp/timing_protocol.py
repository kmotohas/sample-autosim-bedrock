"""E5: one resident window, a cold call and 20 separately fenced warm calls."""
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np


def hardware(gpu=None):
    info = dict(line.split(':', 1) for line in Path('/proc/cpuinfo').read_text().splitlines() if ':' in line)
    info = {key.strip(): value.strip() for key, value in info.items()}
    product = Path('/sys/devices/virtual/dmi/id/product_name')
    instance = os.getenv('TIMING_INSTANCE_TYPE') or (product.read_text().strip() if product.is_file() else None)
    cpu = info.get('model name') or ' '.join(filter(None, [platform.machine(), info.get('CPU implementer'), info.get('CPU part')]))
    return dict(instance_type=instance or 'unavailable', cpu_model=cpu, gpu_model=gpu)


def elapsed(fn, sync=lambda value: None):
    start = perf_counter()
    value = fn()
    sync(value)
    return value, perf_counter() - start


def window(path):
    with np.load(path, allow_pickle=False) as src:
        if set(src.files) != {'condition_id', 'start', 'frames', 'scalars', 'dt', 'solid_mask'}:
            raise ValueError('expected inputs-only archive')
        row = np.lexsort((src['start'], src['condition_id']))[0]
        history, mask, scalars = (src[key][row] for key in ('frames', 'solid_mask', 'scalars'))
        dt = float(src['dt'][row])
        if history.shape != (4, *mask.shape, 3) or not np.isfinite(dt) or dt <= 0:
            raise ValueError('invalid timing window')
        return (history, mask.astype(bool), scalars, dt), dict(condition_id=int(src['condition_id'][row]), start=int(src['start'][row]), dt=dt)


def measure(method, device, case, setup, upload, call, sync=lambda value: None,
            download=lambda value: None, gpu=None):
    result, first = elapsed(call, sync)
    del result
    samples = []
    for _ in range(20):
        result, duration = elapsed(call, sync)
        samples.append(duration)
        if len(samples) != 20:
            del result
    _, output = elapsed(lambda: download(result)) if device == 'cuda' else (None, 0.)
    return dict(method=method, device=device, window=case, hardware=hardware(gpu), steps=64, batch_size=1,
                repetitions=20, cpu_threads=8 if device == 'cpu' else None, gpu_count=int(device == 'cuda'),
                setup_s=setup, input_transfer_s=upload, output_transfer_s=output, first_call_s=first,
                samples_s=samples, median_s=float(np.median(samples)), p95_s=float(np.percentile(samples, 95)))
