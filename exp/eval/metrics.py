"""Fixed 64-frame wake diagnostics; all spatial reductions exclude solids."""
import numpy as np

from data import frames


def curve(pred, truth, region, speed):
    """Field-mean sqrt(spatial MSE / (spatial variance + 1e-6 U²))."""
    actual = truth[:, region].astype(np.float64)
    error = pred[:, region] - actual
    return np.sqrt(np.mean(error**2, axis=1) / (actual.var(axis=1) + 1e-6 * speed**2)).mean(axis=-1)


def geometry(mask):
    rows, cols = np.nonzero(mask)
    if not rows.size or cols.max() >= mask.shape[1] - 3:
        raise ValueError('Expected a body and at least three downstream columns')
    edge = cols.max()
    wake = (~mask) & (np.arange(mask.shape[1]) > edge)
    height = np.ptp(rows) + 1
    stations = edge + .5 + np.array([.5, 1., 2.]) * height
    if stations[-1] > mask.shape[1]-1:
        raise ValueError('Wake does not extend two body heights downstream')
    return wake, stations, (rows.min() + rows.max()) / 2, height


def sections(field, stations):
    left = stations.astype(int)
    frac = (stations - left)[None, None, :, None]
    right = np.minimum(left + 1, field.shape[2]-1)
    return (1-frac)*field[:, :, left] + frac*field[:, :, right]


def correlation(pred, truth):
    """Spatial Pearson per field then field mean. Identical constants match."""
    identical = (pred == truth).all(axis=1)
    pred = pred - pred.mean(axis=1, keepdims=True)
    truth = truth - truth.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(pred**2, axis=1) * np.sum(truth**2, axis=1))
    return np.divide((pred * truth).sum(axis=1), norm, where=norm > 0, out=identical.astype(float)).mean(axis=-1)


def fluctuation(field):
    return field - field.mean(axis=0)


def log_ratio(numerator, denominator):
    return np.log10(max(numerator, 1e-30) / max(denominator, 1e-30))


def probes(series, dt, height, speed):
    """Vote on three centerline v probes: rms >= .01U, peak >= 25% of AC power."""
    series = fluctuation(series)
    power = abs(np.fft.rfft(series * np.hanning(len(series))[:, None], axis=0)[1:])**2
    bins = power.argmax(axis=0)
    valid = (series.std(axis=0) >= 0.01 * speed) & (power.max(axis=0) >= 0.25 * power.sum(axis=0))
    detected = valid.sum() >= 2
    return bool(detected), float(np.median(bins[valid] + 1) * height / (dt * len(series) * speed)) if detected else None


def diagnostics(pred, truth, mask, speed, dt, dx, flow_class):
    wake, stations, row, height = geometry(mask)
    vrmse = curve(pred, truth, ~mask, speed)
    wake_curve = curve(pred, truth, wake, speed)
    corr = correlation(pred[:, ~mask], truth[:, ~mask])
    pred_wake, true_wake = pred[:, wake], truth[:, wake]
    pred_fluct, true_fluct = fluctuation(pred_wake), fluctuation(true_wake)
    pred_sections, true_sections = sections(pred, stations), sections(truth, stations)
    def signal(field):
        return (1-row%1)*field[:, int(row), :, 1] + (row%1)*field[:, int(np.ceil(row)), :, 1]
    pred_detect, pred_st = probes(signal(pred_sections), dt, height * dx, speed)
    _, true_st = probes(signal(true_sections), dt, height * dx, speed)
    def step_change(field):
        return np.abs(np.diff(field[:, ~mask], axis=0)).mean()
    shedding = flow_class != 'steady'
    return dict(vrmse_t=vrmse, main=vrmse[32:].mean(), short=vrmse[:16].mean(),
                wake_vrmse_t=wake_curve, wake_main=wake_curve[32:].mean(),
                duration=np.logical_and.accumulate(corr >= 0.8).mean(),
                wake_fluct_corr=correlation(pred_fluct, true_fluct).mean(),
                k_log10=log_ratio(np.mean(pred_fluct**2), np.mean(true_fluct**2)),
                k_last_quarter_log10=log_ratio(np.mean(fluctuation(pred_wake[-16:])**2), np.mean(fluctuation(true_wake[-16:])**2)),
                temporal_change_log10=log_ratio(step_change(pred), step_change(truth)),
                temporal_change_last_quarter_log10=log_ratio(step_change(pred[-16:]), step_change(truth[-16:])),
                st_pred_reference=pred_st, st_true_reference=true_st,
                st_abs_error_reference=abs(pred_st - true_st) if None not in (pred_st, true_st) else None,
                profile_rmse_over_u=np.sqrt(np.mean((pred_sections.mean(axis=0) - true_sections.mean(axis=0))**2, axis=(0, 2))) / speed,
                detection_rate=float(pred_detect) if shedding else None,
                false_detection_rate=float(pred_detect) if not shedding else None)


def momentum_deficit(uvp, mask, speed, density=1.2):
    """Station-normal flux: 2∫[ρu(U−u)−p]dy/(ρU²H). v has no normal projection."""
    _, stations, _, height = geometry(mask)
    axial, _, pressure = np.moveaxis(sections(uvp, stations[1:2])[:, :, 0], -1, 0)
    return 2 * (density * axial * (speed - axial) - pressure).sum(axis=1) / (density * speed**2 * height)


def validate_proxy(data, forces):
    """Compare trajectory mean momentum deficits with reference force Cd by ID."""
    lookup = {int(ident): index for index, ident in enumerate(forces['condition_id'])}
    rows = []
    for index, ident in enumerate(data['condition_id']):
        proxy = momentum_deficit(frames(data, index, slice(None)), data['solid_mask'][index].astype(bool), data['inflow_speed'][index]).mean()
        cd = forces['cd'][lookup[int(ident)]].mean()
        rows.append(dict(condition_id=int(ident), proxy=float(proxy), cd=float(cd), error=float(proxy - cd)))
    return dict(conditions=rows, rmse=float(np.sqrt(np.mean([row['error']**2 for row in rows]))))
