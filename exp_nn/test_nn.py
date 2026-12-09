import json

import numpy as np
import pytest
import torch

from data import Split, statistics, subset
from engine import configure, Dynamics
from models import WIDTH
from predict import predict
from synthetic import generate
from train import fit, parser


@pytest.mark.parametrize('name', WIDTH)
def test_model(name, tmp_path):
    generate(tmp_path, height=9, width=13)
    with Split(tmp_path / 'train_pool.npz') as split:
        rows, order = subset(split, 2)
        assert order[:2] == split.ids[rows].tolist() and order == subset(split, 3)[1]
        stats = statistics(split, rows)
        frames, mask, scalars = [tensor[None] for tensor in split.window(0, 0, 0)]
        def run():
            configure(12, 1)
            net = Dynamics(name, 2, stats)
            states = list(net(frames, mask, scalars, 4))
            states[-1].square().mean().backward()
            assert all(param.grad is not None and param.grad.isfinite().all() for param in net.parameters())
            velocity = next(net.velocity(frames, mask, scalars))
            assert torch.all(velocity[0, :, mask[0, 0].bool()] == 0)
            assert states[-1].shape == (1, 3, 9, 13)
            return velocity
        assert torch.equal(run(), run())


def test_training_and_export(tmp_path):
    generate(tmp_path)
    args = parser().parse_args(['--model', 'unet', '--train-size', '2', '--width', '4', '--epochs', '3',
                                '--batch-size', '4', '--updates-per-epoch', '12', '--threads', '1', '--lr', '.005',
                                '--device', 'cpu', '--out', str(tmp_path / 'run'), '--data-dir', str(tmp_path)])
    report = fit(args)
    assert report['history'][-1]['train_loss'] < report['history'][0]['train_loss']
    assert report['best_score'] == min(row['val_vrmse'] for row in report['history'])
    path = predict(args.out / 'best.pt', tmp_path, 'test_id', tmp_path, 'tiny', 'cpu', 1)
    with np.load(path) as archive:
        pred = archive['pred']
        assert pred.shape == (8, 64, 8, 12, 2) and pred.dtype == np.float16
        assert np.isfinite(pred).all() and np.all(pred[:, :, 4, :3] == 0)
        assert archive['condition_id'].tolist() == [9] * 4 + [11] * 4
        assert archive['start'].tolist() == [0, 24, 48, 72] * 2
        metadata = json.loads(archive['meta_json'].item())
        assert metadata['timing']['repetitions'] == 20 and metadata['method'] == 'unet'
