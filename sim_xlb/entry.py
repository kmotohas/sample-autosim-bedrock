"""GPU-only Batch entry; publish completed child files, never credentials or partial archives."""

import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import boto3
import jax


def main():
    mode,run,bucket = (os.environ[key] for key in ('MODE','RUN_ID','DATA_BUCKET'))
    if jax.default_backend()!='gpu': raise RuntimeError('GPU required for Batch')
    module = {'scenario':'run_scenario','map':'map','validate':'validate'}[mode]
    with TemporaryDirectory() as scratch:
        sys.argv = [module,'--out',scratch]
        if mode=='scenario':
            if os.environ.get('DIAGNOSTIC_ONLY')!='1': raise RuntimeError('production is on hold')
            sys.argv += ['--split',os.environ['SPLIT'],'--diagnostic-only','--collision',os.environ['COLLISION']]
        runpy.run_module('sim_xlb.'+module,run_name='__main__')
        client = boto3.client('s3')
        for path in Path(scratch).rglob('*'):
            if path.is_file(): client.upload_file(str(path),bucket,f'runs/{run}/scenarios/{mode}/{path.relative_to(scratch)}')


if __name__ == '__main__': main()
