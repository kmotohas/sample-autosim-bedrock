"""GPU-only Batch entry; publish completed child files, never credentials or partial archives."""

import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import boto3
import jax


def main():
    mode, bucket = (os.environ[key] for key in ('MODE','DATA_BUCKET'))
    if jax.default_backend()!='gpu': raise RuntimeError('GPU required for Batch')
    if mode in ('timing', 'timing_state'):
        import json
        from .timing import benchmark, prepare
        client = boto3.client('s3')
        with TemporaryDirectory() as scratch:
            local = Path(scratch)/'source.npz'
            client.download_file(bucket, os.environ['SOURCE_KEY'], str(local))
            out = Path(scratch)/'result.npz'
            if mode == 'timing_state':
                prepare(local, out, int(os.environ['UPSTREAM_H']))
            else:
                out.write_text(json.dumps(benchmark(local), allow_nan=False))
            client.upload_file(str(out), bucket, os.environ['OUT_KEY'])
        return
    run = os.environ['RUN_ID']
    module = {'scenario':'run_scenario','map':'map','validate':'validate','upstream':'upstream'}[mode]
    with TemporaryDirectory() as scratch:
        sys.argv = [module,'--out',scratch]
        # Re-run one case as a plain job: Batch strips user-set AWS_BATCH_* variables.
        if os.environ.get('CASE_INDEX'):
            sys.argv += ['--index',os.environ['CASE_INDEX']]
        if mode=='scenario':
            # Production KBC trajectories; UPSTREAM_H must be the value chosen by the upstream gate.
            sys.argv += ['--split',os.environ['SPLIT'],'--collision',os.environ.get('COLLISION','kbc'),
                         '--upstream-h',os.environ['UPSTREAM_H']]
        runpy.run_module('sim_xlb.'+module,run_name='__main__')
        client = boto3.client('s3')
        for path in Path(scratch).rglob('*'):
            if path.is_file(): client.upload_file(str(path),bucket,f'runs/{run}/scenarios/{mode}/{path.relative_to(scratch)}')


if __name__ == '__main__': main()
