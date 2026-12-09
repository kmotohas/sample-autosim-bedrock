"""Score canonical interface-v2 predictions without importing predictor code."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in ('', None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FIELDS, H, STARTS, frames, mapped, windows
from eval.metrics import curve, diagnostics, momentum_deficit, validate_proxy

FAILURE = 1e9


def bounds(data, index, mask):
    """Paper C.1: reference trajectory range extended by its width at each end."""
    limits = []
    for field in FIELDS[:2]:
        fluid = data[field][index][:, ~mask]
        low, high = float(fluid.min()), float(fluid.max())
        limits.append((2 * low - high, 2 * high - low))
    return np.array(limits).T


def ranked(pred, truth, mask, speed, limits):
    values = pred[:, ~mask]
    failed = ((~np.isfinite(values)) | (values < limits[0]) | (values > limits[1])).any(axis=(1, 2))
    with np.errstate(invalid='ignore'):
        scores = curve(pred, truth, ~mask, speed)
    if (scores[~failed] >= FAILURE).any():
        raise ValueError('Valid score exceeds reserved failure penalty')
    return np.where(failed, FAILURE, scores), failed


def clean(value):
    if isinstance(value, dict):
        return {key: clean(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(val) for val in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def average(rows):
    result = {}
    for key in rows[0]:
        vals = [row[key] for row in rows]
        if isinstance(vals[0], dict):
            result[key] = average(vals)
        elif any(val is None for val in vals):
            result[key] = None
        else:
            result[key] = np.mean(vals, axis=0)
    return result


def score(data, prediction, dx=0.025):
    expected = list(windows(data))
    pred = prediction['pred']
    if pred.shape != (len(expected), H, *data['solid_mask'].shape[1:], 2) or pred.dtype != np.float16:
        raise ValueError('Invalid prediction shape/dtype')
    for key, column in [('condition_id', 1), ('start', 2)]:
        if prediction[key].dtype != np.int64 or not np.array_equal(prediction[key], [item[column] for item in expected]):
            raise ValueError(f'Invalid canonical {key}')
    metadata = json.loads(prediction['meta_json'].item())
    rows, summaries = [], []
    for number, (index, ident, start) in enumerate(expected):
        mask = data['solid_mask'][index].astype(bool)
        speed = data['inflow_speed'][index]
        if start == 0:
            limits = bounds(data, index, mask)
            group, first_steps = [], []
        reference = frames(data, index, slice(start + 4, start + 4 + H))
        truth = reference[..., :2].astype(float)
        estimate = pred[number].astype(float)
        estimate[:, mask] = 0
        ranked_t, failed = ranked(estimate, truth, mask, speed, limits)
        first = int(np.argmax(failed)) + 1 if failed.any() else None
        args = (truth, mask, speed, data['dt'][index], dx, data['flow_class'][index])
        with np.errstate(invalid='ignore', divide='ignore'):
            raw = diagnostics(estimate, *args)
            clipped = diagnostics(np.clip(estimate, *limits), *args) if failed.any() else raw
        metrics = dict(unclipped=raw, clipped=clipped, ranked_t=ranked_t, main=ranked_t[32:].mean(), short=ranked_t[:16].mean(), divergence_rate=float(failed.any()), momentum_deficit_reference=momentum_deficit(reference, mask, speed).mean())
        rows.append(dict(condition_id=ident, start=start, first_failure_step=first, **metrics))
        group.append(metrics)
        first_steps.append(first)
        if start == STARTS[-1]:
            summaries.append(dict(condition_id=ident, first_failure_steps=first_steps, **average(group)))
    split = {'divergence_rate': np.mean([row['divergence_rate'] for row in summaries])}
    for key in ('detection_rate', 'false_detection_rate'):
        values = [row['unclipped'][key] for row in summaries if row['unclipped'][key] is not None]
        split[key] = np.mean(values) if values else None
    return clean(dict(meta=metadata, failure_penalty=FAILURE, st_reference_only=True, split=split, per_window=rows, per_condition=summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('truth', 'pred', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--forces', type=Path)
    parser.add_argument('--dx', type=float, default=0.025)
    args = parser.parse_args()
    with mapped(args.truth) as data, mapped(args.pred) as pred:
        result = score(data, pred, args.dx)
        if args.forces:
            with np.load(args.forces) as forces:
                result['momentum_deficit_validation'] = validate_proxy(data, forces)
    args.out.write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
