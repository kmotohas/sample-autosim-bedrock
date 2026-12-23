import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from data import FIELDS, frames
from eval.metrics import diagnostics, momentum_deficit, validate_proxy
from eval.score import FAILURE, score
from eval.stats import bootstrap, h1, h2, h3, holm, rankings, repetitions
from synthetic import fixture


def test_exact_and_frozen():
    data = fixture([0])
    truth = frames(data, 0, slice(4, 68), FIELDS[:2]).astype(float)
    mask = data['solid_mask'][0].astype(bool)
    args = truth, mask, 10., .001, .025, 'periodic'
    exact = diagnostics(truth, *args)
    assert exact['main'] == exact['short'] == exact['k_log10'] == exact['k_last_quarter_log10'] == 0
    assert exact['duration'] == exact['detection_rate'] == 1
    assert exact['wake_fluct_corr'] == pytest.approx(1)
    assert exact['st_pred_reference'] == pytest.approx(.1 / (16 * .001 * 10))
    pred = np.repeat(frames(data, 0, slice(3, 4), FIELDS[:2]), 64, axis=0).astype(float)
    frozen = diagnostics(pred, *args)
    np.testing.assert_allclose(frozen['vrmse_t'][15::16], 0, atol=1e-7)
    assert frozen['main'] > 0 and frozen['duration'] < 1
    assert frozen['temporal_change_log10'] < -20 and frozen['k_log10'] < -20
    assert frozen['detection_rate'] == 0 and frozen['st_pred_reference'] is None


def test_failure_and_order():
    data = fixture([9, 2])
    starts = [0, 24, 48, 72]*2
    pred = np.stack([frames(data, index, slice(start+4, start+68), FIELDS[:2]) for index in (1, 0) for start in starts[:4]]).astype('f2')
    payload = dict(pred=pred, condition_id=np.repeat([2, 9], 4), start=np.array(starts), meta_json=np.array('{}'))
    pred[0, 32, 0, 0, 0] = np.nan
    pred[0, 33, 0, 0, 0] = 300
    report = score(data, payload)
    json.dumps(report, allow_nan=False)
    row = report['per_window'][0]
    assert row['first_failure_step'] == 33
    assert row['ranked_t'][32:34] == [FAILURE, FAILURE]
    assert row['unclipped']['vrmse_t'][32] is None
    assert row['unclipped']['vrmse_t'][33] > row['clipped']['vrmse_t'][33]
    assert report['per_condition'][0]['main'] >= FAILURE / 64
    assert report['split']['divergence_rate'] == 1/8
    payload['condition_id'] = payload['condition_id'][::-1]
    with pytest.raises(ValueError, match='canonical'):
        score(data, payload)


def test_pressure_proxy():
    data = fixture([12])
    uvp = frames(data, 0, slice(None))
    base = momentum_deficit(uvp, data['solid_mask'][0].astype(bool), 10.)
    uvp[..., 2] += 1
    shifted = momentum_deficit(uvp, data['solid_mask'][0].astype(bool), 10.)
    np.testing.assert_allclose(shifted-base, -2*8/(1.2*100*4), atol=1e-7)
    assert validate_proxy(data, dict(cd=base[None], condition_id=[12]))['rmse'] == 0


def test_statistics():
    left, right = {2: 1., 4: 2., 9: 3.}, {9: 6., 2: 2., 4: 4.}
    assert bootstrap(left, right, seed=42) == bootstrap(left, right, seed=42)
    assert h2(left, right)['ci'] == [.5, .5]
    assert h1(left, dict.fromkeys(('a','b','c','d'), right))['passed_ci']
    assert h3(left, right, {18: 3., 24: 4.}, {18: 7., 24: 8.})['upper_below_margin']
    np.testing.assert_allclose(holm([.01, .04, .03, .002]), [.03, .06, .06, .008])
    ranked = rankings(dict(first=left, second=right, third={key: 10 for key in left}))
    assert ranked['mean_ranks']['first'] == 1 and ranked['nemenyi_cd'] > 0
    report = dict(per_condition=[dict(condition_id=key, main=value) for key, value in left.items()])
    assert repetitions([report, report])['median_by_condition'] == left
    with pytest.raises(ValueError):
        bootstrap(left, {0: 1.})


@pytest.mark.parametrize('method', ['persistence', 'analog', 'pod'])
def test_cli(method, tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1'}
    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=root, check=True, env=env)
    run('-m', 'synthetic', tmp_path)
    target = tmp_path / 'test_id.npz'
    run('-m', 'make_inputs', '--truth', target)
    run('-m', 'baselines.run', method, '--train', tmp_path/'train_pool.npz', '--val', tmp_path/'val.npz', '--input', tmp_path/'test_id_inputs.npz', '--out-root', tmp_path, '--ranks', 2, 4, '--alphas', .01, 1.)
    payload = tmp_path/method/'default'/target.name
    run(root/'eval'/'score.py', '--truth', target, '--pred', payload, '--out', tmp_path/'scores.json')
    report = json.loads((tmp_path/'scores.json').read_text())
    assert len(report['per_window']) == 8 and len(report['per_condition']) == 2
    assert report['meta']['method'] == method
    if method == 'pod':
        assert len(report['meta']['trials']) == 4
        assert report['meta']['selected']['validation_main'] == min(row['validation_main'] for row in report['meta']['trials'])
    if method != 'persistence':
        assert report['meta']['train_condition_ids'] == [0, 1]
        (tmp_path/'condition_order.json').write_text('[1,0]')
        run('-m', 'baselines.run', method, '--train', tmp_path/'train_pool.npz', '--train-size', 1,
            '--val', tmp_path/'val.npz', '--input', tmp_path/'test_id_inputs.npz', '--out-root', tmp_path,
            '--ranks', 2, '--alphas', 1.)
        with np.load(payload) as subset:
            meta = json.loads(subset['meta_json'].item())
            assert meta['train_size'] == 1 and meta['train_condition_ids'] == [1]
