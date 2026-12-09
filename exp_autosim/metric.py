"""Validation objective for the confined-tunnel experiment."""
import numpy as np


def main_vrmse(pred, truth, sample, profile):
    """Mean over steps 33–64 and u,v of sqrt(fluid MSE / (fluid variance + 1e-6 U²))."""
    if len(pred) < 64 or len(truth) < 64:
        return None
    fluid = sample['static_fields'][..., 0] == 0
    target = truth[32:64, fluid, :2]
    error = pred[32:64, fluid, :2] - target
    return float(np.sqrt((error**2).mean(axis=1) /
                         (target.var(axis=1) + 1e-6 * sample['scalars'][0]**2)).mean())


def objective(values):
    return values.get('valMainVrmse'), None
