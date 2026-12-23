"""Autoregressive dynamics in standardized space; return physical units for scoring."""

import os
import random

import numpy as np
import torch
from torch import nn

from models import build


def configure(seed, threads=8):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class Dynamics(nn.Module):
    def __init__(self, model, width, stats):
        super().__init__()
        self.net = build(model, width)
        for key, value in stats.items():
            self.register_buffer(key, value.reshape(-1, 1, 1))

    def forward(self, frames, mask, scalars, horizon):
        history = (frames - self.mean) / self.scale
        static = (scalars[..., None, None] - self.static_mean) / self.static_scale
        context = torch.cat((mask, static.expand(-1, -1, *frames.shape[-2:])), 1)
        for _ in range(horizon):
            result = self.net(torch.cat((history.flatten(1, 2), context), 1))
            result = torch.where(mask.bool(), -self.mean / self.scale, result)
            yield result
            history = torch.cat((history[:, 1:], result[:, None]), 1)

    def velocity(self, frames, mask, scalars):
        for result in self(frames, mask, scalars, 64):
            yield (result[:, :2] * self.scale[:2] + self.mean[:2]).masked_fill(mask.bool(), 0)


@torch.inference_mode()
def validate(model, split, device):
    """Mean over canonical windows, steps 33–64, and u/v of sqrt(MSE/(Var+eps))."""
    scores = []
    model.eval()
    for row, start in split.scoring():
        frames, mask, scalars = (value.unsqueeze(0).to(device) for value in split.window(row, start, 64))
        fluid = ~mask[0, 0].bool()
        truth = frames[0, 36:, :2, :, :][:, :, fluid].double()
        denominator = truth.var(-1, unbiased=False) + 1e-6 * split.arrays['inflow_speed'][row]**2
        errors = []
        for index, velocity in enumerate(model.velocity(frames[:, :4], mask, scalars)):
            if index >= 32:
                errors.append((velocity[0, :, fluid].double() - truth[index - 32]).square().mean(-1))
        scores.append((torch.stack(errors) / denominator).sqrt().mean().item())
    score = float(np.mean(scores))
    return score if np.isfinite(score) else float('inf')
