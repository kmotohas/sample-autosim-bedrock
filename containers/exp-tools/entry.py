"""One allowlisted tool per job; single-object output except report (output prefix)."""
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

import boto3


def location(env, key):
    uri = urlsplit(env[key])
    if uri.scheme != 's3' or not uri.netloc or not uri.path.strip('/') or uri.query or uri.fragment:
        raise ValueError(f'{key} must name an S3 object or prefix')
    return uri.netloc, uri.path.strip('/')


def dispatch(env, client, root):
    def fetch(key, name):
        path = root/name
        client.download_file(*location(env, key), str(path))
        return str(path)
    def run(module, *args):
        subprocess.run([sys.executable, '-m', module, *map(str, args)], check=True)
    tool = env['TOOL']
    out = root/'out'
    out.mkdir()
    target = location(env, 'OUT_URI')
    if tool in ('timing', 'timing_merge'):
        import json
        if tool == 'timing':
            from time_baseline import benchmark
            value = benchmark(env['METHOD'], fetch('INPUT_URI', 'inputs.npz'),
                              fetch('TRAIN_URI', 'train.npz') if 'TRAIN_URI' in env else None,
                              fetch('VAL_URI', 'val.npz') if 'VAL_URI' in env else None,
                              int(env['TRAIN_SIZE']) if 'TRAIN_SIZE' in env else None,
                              fetch('ORDER_URI', 'order.json') if 'ORDER_URI' in env else None, int(env.get('SEED', 0)))
        else:
            from timing_merge import merge
            bucket, prefix = location(env, 'TIMINGS_URI')
            documents = []
            for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix+'/'):
                for item in page.get('Contents', []):
                    if item['Key'].endswith('.json'):
                        documents.append(json.loads(client.get_object(Bucket=bucket, Key=item['Key'])['Body'].read()))
            value = merge(documents, env['NETWORK'])
        path = out/'timing.json'
        path.write_text(json.dumps(value, allow_nan=False))
        client.upload_file(str(path), *target)
        return
    if tool == 'assemble':
        # SCENARIOS_URI: prefix with <split>/NNNN.npz from run_scenario_v2; OUT_URI: data prefix.
        split = env['SPLIT']
        bucket, prefix = location(env, 'SCENARIOS_URI')
        raw = root/'raw'/split
        raw.mkdir(parents=True)
        for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=f'{prefix}/{split}/'):
            for item in page.get('Contents', []):
                name = PurePosixPath(item['Key']).name
                if name.endswith('.npz') and name[:-4].isdigit():
                    client.download_file(bucket, item['Key'], str(raw/name))
        ids = [arg for key, flag in (('SOLVER_ID', '--solver-id'), ('DESIGN_ID', '--design-id'))
               if env.get(key) for arg in (flag, env[key])]
        subprocess.run([sys.executable, '-m', 'cfd.assemble_v2', '--in-dir', str(root/'raw'), '--out-dir', str(out),
                        '--split', split, *ids], check=True, cwd='/app/sim')
        if split == 'train_pool':
            import json
            import numpy as np
            with np.load(out/'train_pool.npz') as data:
                ids = data['condition_id']
            order = np.random.default_rng(0).permutation(np.argsort(ids))  # same rule as exp_nn/data.py subset()
            (out/'condition_order.json').write_text(json.dumps(ids[order].tolist()))
        for product in sorted(out.iterdir()):
            client.upload_file(str(product), target[0], target[1]+'/'+product.name)
        return
    if tool == 'make_inputs':
        path = out/'inputs.npz'
        run('make_inputs', '--truth', fetch('TRUTH_URI', 'truth.npz'), '--out', path)
    elif tool in ('baseline', 'coarse_lbm', 'hybrid'):
        src = fetch('INPUT_URI', 'split_inputs.npz')
        label = env.get('RUN_LABEL', 'default')
        if label in ('', '.', '..') or Path(label).name != label:
            raise ValueError('invalid run label')
        if tool == 'coarse_lbm':
            path = out/'split.npz'
            run('baselines.coarse_lbm', '--input', src, '--variant', env.get('VARIANT', 'eq'), '--run-label', label, '--out', path)
        else:
            method = 'hybrid' if tool == 'hybrid' else env['METHOD']
            if method not in ('persistence', 'analog', 'pod', 'hybrid'):
                raise ValueError('unknown baseline')
            options = []
            if method != 'persistence':
                options += ['--train', fetch('TRAIN_URI', 'train_pool.npz')]
                if 'TRAIN_SIZE' in env:
                    options += ['--train-size', env['TRAIN_SIZE'], '--order', fetch('ORDER_URI', 'condition_order.json')]
            if method in ('pod', 'hybrid'):
                options += ['--val', fetch('VAL_URI', 'val.npz')]
            options += ['--input', src, '--run-label', label, '--seed', env.get('SEED', '0')]
            if method == 'hybrid':
                path = out/'split.npz'
                run('baselines.hybrid', '--out', path, *options)
            else:
                run('baselines.run', method, '--out-root', out, *options)
                path = out/method/label/'split.npz'
    elif tool == 'score':
        path = out/'metrics.json'
        extra = ['--forces', fetch('FORCES_URI', 'forces.npz')] if 'FORCES_URI' in env else []
        run('eval.score', '--truth', fetch('TRUTH_URI', 'truth.npz'), '--pred', fetch('PRED_URI', 'pred.npz'), '--out', path, *extra)
    elif tool == 'report':
        bucket, prefix = location(env, 'METRICS_URI')
        data = root/'metrics'
        for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix+'/'):
            for item in page.get('Contents', []):
                key = item['Key']
                suffix = PurePosixPath(key.removeprefix(prefix+'/'))
                if suffix.name != 'metrics.json':
                    continue
                if suffix.is_absolute() or '..' in suffix.parts or len(suffix.parts) != 5:
                    raise ValueError('unexpected metrics path')
                local = data/suffix
                local.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(local))
        extra = ['--timing', fetch('TIMING_URI', 'timing.json')] if 'TIMING_URI' in env else []
        run('report', '--root', data, '--out', out, *extra)
        for product in sorted(out.iterdir()):
            client.upload_file(str(product), target[0], target[1]+'/'+product.name)
        return
    else:
        raise ValueError(f'unknown TOOL: {tool}')
    client.upload_file(str(path), *target)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        dispatch(os.environ, boto3.client('s3'), Path(temp))
