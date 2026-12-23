import json

import numpy as np
import pytest
import torch

from data import Split, statistics, subset
from engine import configure, Dynamics
from models import WIDTH
from predict import benchmark, predict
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


def write_inputs(truth, output):
    """Same projection as exp/make_inputs.py (interface §2-3): 4 input frames per scoring window only."""
    with np.load(truth) as data:
        order = np.argsort(data['condition_id'], kind='stable')
        pairs = [(row, start) for row in order for start in (0, 24, 48, 72)]
        rows = np.array([row for row, _ in pairs])
        fields = np.stack([data[key] for key in ('velocity_x', 'velocity_y', 'pressure')], -1)
        scalars = np.stack([data[key] for key in ('inflow_speed', 'slant_angle', 'ground_clearance',
                                                   'reynolds_number')], -1)
        np.savez(output, frames=np.stack([fields[row, start:start + 4] for row, start in pairs]),
                 condition_id=data['condition_id'][rows], start=np.array([start for _, start in pairs]),
                 solid_mask=data['solid_mask'][rows], dt=data['dt'][rows], scalars=scalars[rows])


def test_training_and_export(tmp_path):
    generate(tmp_path)
    args = parser().parse_args(['--model', 'unet', '--train-size', '2', '--width', '4', '--epochs', '3',
                                '--batch-size', '4', '--updates-per-epoch', '12', '--threads', '1', '--lr', '.005',
                                '--device', 'cpu', '--out', str(tmp_path / 'run'), '--data-dir', str(tmp_path)])
    report = fit(args)
    assert report['history'][-1]['train_loss'] < report['history'][0]['train_loss']
    assert report['best_score'] == min(row['val_vrmse'] for row in report['history'])
    write_inputs(tmp_path / 'test_id.npz', tmp_path / 'test_id_inputs.npz')
    clock = benchmark(args.out/'best.pt', tmp_path/'test_id_inputs.npz', 'cpu')
    assert clock['cpu_threads'] == 8 and len(clock['samples_s']) == 20 and clock['method'] == 'unet'
    path = predict(args.out / 'best.pt', tmp_path, 'test_id', tmp_path, 'tiny', 'cpu', 1)
    with np.load(path) as archive:
        pred = archive['pred']
        assert pred.shape == (8, 64, 8, 12, 2) and pred.dtype == np.float16
        assert np.isfinite(pred).all() and np.all(pred[:, :, 4, :3] == 0)
        assert archive['condition_id'].tolist() == [9] * 4 + [11] * 4
        assert archive['start'].tolist() == [0, 24, 48, 72] * 2
        metadata = json.loads(archive['meta_json'].item())
        assert metadata['timing']['repetitions'] == 20 and metadata['method'] == 'unet'
