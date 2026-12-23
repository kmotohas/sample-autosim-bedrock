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


def e6(pred, truth, sample, profile):
    main = main_vrmse(pred, truth, sample, profile)
    if main is None:
        return None
    solid = sample['static_fields'][..., 0] != 0
    wake = ~solid & (np.arange(solid.shape[1]) > np.nonzero(solid)[1].max())
    forecast, target = (field[:64, wake, :2].astype(np.float64) for field in (pred, truth))
    late = target[32:]
    wake_score = np.sqrt(((forecast[32:] - late)**2).mean(axis=1) /
                         (late.var(axis=1) + 1e-6 * sample['scalars'][0]**2)).mean()
    def energy(field):  # wake fluctuation KE: per-cell time variance of u and v (time mean removed)
        return max(field.var(axis=0).mean(), 1e-30)
    # Equal weight for late wake vRMSE; 0.25 per decade of KE ratio error, capped at 3 decades so a frozen
    # forecast (KE ratio ~0) costs 0.75 instead of dominating. A factor-2 KE error costs 0.075.
    log_ratio = min(abs(np.log10(energy(forecast) / energy(target))), 3.)
    return float(main + 1.0 * wake_score + 0.25 * log_ratio)


def objective(values):
    return values.get('valE6', values.get('valMainVrmse')), None
