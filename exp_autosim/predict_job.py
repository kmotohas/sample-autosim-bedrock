"""Batch job: run one selected AutoSim program on test inputs (no truth, no Bedrock).

Environment:
  CANDIDATE_URI  s3://.../candidate.py of the reported version
  DATA_URI       s3://.../data/ prefix holding train_pool.npz and condition_order.json (for fit)
  INPUTS_URI     s3://.../inputs/<split>_inputs.npz
  OUT_URI        s3://.../pred/autosim/<label>/<split>.npz
  TRAIN_SIZE, RUN_LABEL, SEED (optional)
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import boto3


def location(uri, prefix=False):
    parsed = urlsplit(uri)
    path = parsed.path.strip('/')
    if parsed.scheme != 's3' or not parsed.netloc or not path or parsed.query or parsed.fragment:
        raise ValueError(f'expected an s3 URI, got {uri!r}')
    return parsed.netloc, path + '/' if prefix else path


def evaluator_python():
    """The interpreter AutoSim used to score candidates during the search (same libraries, e.g. scipy)."""
    shown = subprocess.run(['autosim', 'setup', '--show'], check=True, capture_output=True, text=True).stdout
    for line in shown.splitlines():
        if 'AUTOSIM_EVAL_PYTHON=' in line:
            return line.split('AUTOSIM_EVAL_PYTHON=', 1)[1].strip().strip('"\'')
    raise RuntimeError('autosim setup --show did not report AUTOSIM_EVAL_PYTHON')


def main():
    s3 = boto3.client('s3')
    with tempfile.TemporaryDirectory(dir='/work') as temp:
        root = Path(temp)
        files = {'candidate': location(os.environ['CANDIDATE_URI']), 'inputs': location(os.environ['INPUTS_URI'])}
        bucket, data = location(os.environ['DATA_URI'], prefix=True)
        files['train-pool'] = (bucket, data + 'train_pool.npz')
        files['order'] = (bucket, data + 'condition_order.json')
        local = {}
        for name, (src_bucket, key) in files.items():
            local[name] = root / Path(key).name
            s3.download_file(src_bucket, key, str(local[name]))
        out = root / 'pred.npz'
        cmd = [evaluator_python(), str(Path(__file__).with_name('predict.py')),
               '--train-size', os.environ['TRAIN_SIZE'], '--run-label', os.environ['RUN_LABEL'],
               '--seed', os.environ.get('SEED', '0'), '--out', str(out)]
        for name, path in local.items():
            cmd += ['--' + name, str(path)]
        if os.getenv('MODE') == 'timing':
            cmd.append('--timing')
        subprocess.run(cmd, check=True)
        if os.getenv('MODE') == 'timing':
            clock = json.loads(out.read_text())
            clock['candidate'] = os.environ['CANDIDATE_URI']
            out.write_text(json.dumps(clock, allow_nan=False))
        s3.upload_file(str(out), *location(os.environ['OUT_URI']))
        print('uploaded', os.environ['OUT_URI'], flush=True)


if __name__ == '__main__':
    main()
