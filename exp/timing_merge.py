"""Validate and merge a complete E5 benchmark panel for the report's H4 inputs."""
import numpy as np

NETWORKS = ('unet', 'convnext', 'fno', 'unet_multistep')
BASELINES = ('persistence', 'analog', 'pod', 'coarse_lbm', 'hybrid')


def merge(documents, network):
    if network not in NETWORKS:
        raise ValueError('specify the validation-selected network')
    records = {}
    expected = {(name, 'cpu') for name in (*BASELINES, 'autosim', *NETWORKS)} | {(name, 'cuda') for name in (*NETWORKS, 'xlb')}
    sample = None
    for document in documents:
        for row in document if isinstance(document, list) else [document]:
            key = (row['method'], row['device'])
            if key not in expected or key in records:
                raise ValueError(f'duplicate or unexpected benchmark {key}')
            clock = row['samples_s']
            if (row['batch_size'], row['steps'], row['repetitions'], len(clock)) != (1, 64, 20, 20):
                raise ValueError('incompatible timing protocol')
            if not np.all(np.isfinite(clock)) or min(clock) <= 0 or not np.allclose(
                    [row['median_s'], row['p95_s']], np.percentile(clock, [50, 95]), atol=0):
                raise ValueError('invalid timing samples or quantiles')
            durations = [row[name] for name in ('first_call_s', 'setup_s', 'input_transfer_s', 'output_transfer_s')]
            machine = row['hardware']
            if (not all(np.isfinite(durations)) or min(durations) < 0 or not machine['cpu_model'] or
                    machine['instance_type'] in ('', 'unavailable', None) or row['gpu_count'] != int(key[1] == 'cuda') or
                    (not machine['gpu_model'] if key[1] == 'cuda' else row['cpu_threads'] != 8)):
                raise ValueError('missing setup, transfer or machine data')
            case = row['window']
            if (set(case) != {'condition_id', 'start', 'dt'} or not isinstance(case['condition_id'], int)
                    or not isinstance(case['start'], int) or case['start'] < 0 or not np.isfinite(case['dt']) or case['dt'] <= 0):
                raise ValueError('invalid benchmark window')
            if sample is not None and case != sample:
                raise ValueError('unmatched forecast window or physical time')
            sample = case
            records[key] = row
    if set(records) != expected:
        raise ValueError(f'missing benchmarks: {sorted(expected - records.keys())}')
    cpu, gpu = records['autosim', 'cpu'], records[network, 'cuda']
    return dict(batch_size=1, steps=64, repetitions=20, cpu_threads=8, gpu_count=1, network=network,
                window=sample, hardware=dict(cpu=cpu['hardware'], cuda=gpu['hardware']),
                autosim_cpu_median_s=cpu['median_s'], nn_gpu_median_s=gpu['median_s'],
                records=[records[key] for key in sorted(records)])
