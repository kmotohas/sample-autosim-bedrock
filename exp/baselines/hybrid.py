"""Correct each saved coarse velocity with a small residual CNN (no feedback)."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from baselines.coarse_lbm import CoarseLBM
from baselines.run import infer, write
from data import FIELDS, H, conditions, frames, inputs, mapped, training_subset, windows
from eval.score import bounds, ranked


class Hybrid:
    def __init__(self, seed, device, resolution=1.):
        torch.manual_seed(seed)
        self.device = device
        self.coarse = CoarseLBM('neq', resolution)
        self.net = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(12, 2, 3, padding=1)).to(device)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def correct(self, velocity, mask, speed):
        features = np.dstack((velocity/speed, mask)).astype('f4')
        tensor = torch.from_numpy(features).permute(2, 0, 1)[None].to(self.device)
        output = (tensor[:, :2]+self.net(tensor))*(1-tensor[:, 2:])*speed
        return output[0].permute(1, 2, 0)

    @torch.inference_mode()
    def predict(self, history, mask, scalars, dt):
        return np.stack([self.correct(step, mask, scalars[0]).cpu().numpy()
                         for step in self.coarse.rollout(history, mask, scalars, dt)])


def train(model, training, val, epochs, seed, windows_per_condition=39):
    begin = time.perf_counter()
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=.001)
    scalars = conditions(training)
    starts = np.arange(0, training[FIELDS[0]].shape[1]-4, 4)
    samples = min(len(starts), windows_per_condition)
    trials, selected = [], None
    if not len(scalars) or samples < 1 or epochs < 1:
        raise ValueError('need training windows and at least one epoch')
    update_seconds = validation_seconds = 0.
    for epoch in range(epochs):
        tick = time.perf_counter()
        pairs = [(row, start) for row in range(len(scalars))
                 for start in (starts if samples == len(starts) else rng.choice(starts, samples, replace=False))]
        for index in rng.permutation(len(pairs)):
            row, start = pairs[index]
            mask = training['solid_mask'][row].astype(bool)
            history = frames(training, row, slice(start, start+4))
            step = next(model.coarse.rollout(history, mask, scalars[row], training['dt'][row], 1))
            prediction = model.correct(step, mask, scalars[row, 0])
            target = torch.from_numpy(frames(training, row, start+4, FIELDS[:2])).to(model.device)
            loss = ((prediction-target)/scalars[row, 0]).square().sum()/(2*(~mask).sum())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        update_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        scores = []
        for row, _, start in windows(val):
            mask = val['solid_mask'][row].astype(bool)
            prediction = infer(model, val, row, start).astype('f2')
            target = frames(val, row, slice(start+4, start+4+H), FIELDS[:2])
            error, _ = ranked(prediction, target, mask, val['inflow_speed'][row], bounds(val, row, mask))
            scores.append(error[32:].mean())
        trials.append(float(np.mean(scores)))
        validation_seconds += time.perf_counter()-tick
        if np.argmin(trials) == epoch:
            selected = copy.deepcopy(model.net.state_dict())
    model.net.load_state_dict(selected)
    return dict(validation_main=trials, selected_epoch=1+int(np.argmin(trials)),
                training=dict(epochs=epochs, updates=epochs*len(pairs), windows_per_condition_per_epoch=samples,
                              available_starts_per_condition=len(starts), sampling=('all' if samples == len(starts)
                              else 'seeded without replacement per condition per epoch'),
                              validation_windows_per_epoch=len(scores), update_seconds=update_seconds,
                              validation_seconds=validation_seconds, seconds=time.perf_counter()-begin))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'val', 'input', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--train-size', type=int)
    parser.add_argument('--order', type=Path)
    parser.add_argument('--run-label', default='default')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    model = Hybrid(args.seed, args.device)
    with mapped(args.train) as training, mapped(args.val) as val:
        training, metadata = training_subset(training, args.train_size, args.order or args.train.with_name('condition_order.json'))
        extra = train(model, training, val, args.epochs, args.seed)
    with inputs(args.input) as data:
        write(model, data, args.out, dict(method='hybrid', run_label=args.run_label, seed=args.seed,
                                         versions=dict(torch=str(torch.__version__), interface=2), **metadata, **extra))
