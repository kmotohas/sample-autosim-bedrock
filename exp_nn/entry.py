"""Train on train_pool and val only; publish local outputs to an explicit S3 run prefix."""

import os
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import boto3

from train import fit, parser


def prefix(name):
    uri = urlsplit(os.environ[name])
    if uri.scheme != 's3' or not uri.netloc or uri.query or uri.fragment:
        raise ValueError(f'{name} must be an s3://bucket/prefix URI')
    return uri.netloc, uri.path.strip('/')


def predict_main():
    """MODE=predict: CHECKPOINT_URI, INPUTS_URI (s3 object <split>_inputs.npz), OUT_URI (object), RUN_LABEL."""
    from predict import predict
    client = boto3.client('s3')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bucket, key = prefix('CHECKPOINT_URI')
        client.download_file(bucket, key, str(root / 'best.pt'))
        bucket, key = prefix('INPUTS_URI')
        name = key.rsplit('/', 1)[-1]
        if not name.endswith('_inputs.npz'):
            raise ValueError('INPUTS_URI must end with <split>_inputs.npz')
        client.download_file(bucket, key, str(root / name))
        if os.environ.get('MODE') == 'timing':
            from predict import benchmark
            path = root / 'timing.json'
            records = [benchmark(root/'best.pt', root/name, device) for device in ('cpu', 'cuda')]
            if any(record['method'] != os.environ['MODEL'] for record in records):
                raise ValueError('checkpoint model mismatch')
            for record in records:
                record['checkpoint'] = os.environ['CHECKPOINT_URI']
            path.write_text(json.dumps(records, allow_nan=False))
            client.upload_file(str(path), *prefix('OUT_URI'))
            return
        path = predict(root / 'best.pt', root, name.removesuffix('_inputs.npz'), root / 'out',
                       os.environ['RUN_LABEL'], 'cuda', 4)
        bucket, key = prefix('OUT_URI')
        client.upload_file(str(path), bucket, key)


def main():
    if os.environ.get('MODE') in ('predict', 'timing'):
        return predict_main()
    source, source_key = prefix('DATA_URI')
    target, target_key = prefix('OUT_URI')
    client = boto3.client('s3')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split in ('train_pool', 'val'):
            name = f'{split}.npz'
            client.download_file(source, '/'.join(filter(None, (source_key, name))), str(root / name))
        options = ['--data-dir', str(root), '--out', str(root / 'out'), '--device', 'cuda']
        for key in ('MODEL', 'TRAIN_SIZE', 'SEED', 'LR', 'WIDTH'):
            if key in os.environ:
                options.extend(('--' + key.lower().replace('_', '-'), os.environ[key]))
        fit(parser().parse_args(options))
        for path in sorted((root / 'out').glob('*')):
            client.upload_file(str(path), target, '/'.join(filter(None, (target_key, path.name))))


if __name__ == '__main__':
    main()
