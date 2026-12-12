"""Cross-check the generated application, offline predictor and agent configurations."""
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from build_app import DATASET, FIELDS, SCALARS, STARTS, build, prepare
from metric import main_vrmse

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent / 'containers/autosim-runner'
sys.path.insert(0, str(RUNNER))
from runner_v2 import MODELS, configure, telemetry


@pytest.fixture
def splits(tmp_path):
    rng = np.random.default_rng(82)
    for name, ids in [('train_pool', [10, 11]), ('val', [33])]:
        arrays = {key: rng.normal(size=(len(ids), 160, 3, 4)).astype('float32') for key in FIELDS}
        mask = np.zeros((len(ids), 3, 4), 'float32')
        mask[:, 1, 2] = 1
        for key in FIELDS:
            arrays[key][:, :, 1, 2] = 0
        arrays.update({key: np.array(ids, dtype='float64') + slot for slot, key in enumerate(SCALARS)})
        np.savez(tmp_path / (name+'.npz'), **arrays, dt=np.full(len(ids), .25), solid_mask=mask,
                 condition_id=ids, flow_class=np.array(['periodic']*len(ids)))
    order = tmp_path / 'condition_order.json'
    order.write_text('[11,10]')
    return tmp_path / 'train_pool.npz', tmp_path / 'val.npz', order


def test_prepare(splits, tmp_path):
    prepare(*splits, 1, tmp_path)
    with np.load(tmp_path / 'trajectories.npz') as data:
        assert set(data) == {*SCALARS, *FIELDS, 'dt', 'solid_mask', 'split'}
        assert data['split'].tolist() == ['train', 'val']
        assert data['inflow_speed'].tolist() == [11, 33]
        assert data['velocity_x'].shape == (2, 140, 3, 4)


def test_mask_and_field_scoring():
    truth = np.zeros((64, 3, 4, 3))
    pred = truth.copy()
    pred[:32] = 99
    pred[32:, ..., 0] = 2
    pred[:, 1, 2] = 999
    pred[..., 2] = 999
    mask = np.zeros((3, 4, 1))
    mask[1, 2] = 1
    assert main_vrmse(pred, truth, {'scalars': [10], 'static_fields': mask}, {}) == pytest.approx(100)


PERSIST = '''import numpy as np
def rollout(initial_window, scalars, dt, n_steps, static_fields):
    assert initial_window.dtype == static_fields.dtype == np.float64
    return np.repeat(initial_window[-1:], n_steps, axis=0)
'''


def test_predict(splits, tmp_path):
    train, val, order = splits
    with np.load(val) as data:
        fields = np.stack([data[key][0] for key in FIELDS], axis=-1)
        frames = np.stack([fields[start:start+4] for start in STARTS])
        inputs = tmp_path / 'val_inputs.npz'
        np.savez(inputs, frames=frames[::-1], solid_mask=np.repeat(data['solid_mask'], 4, axis=0),
                 dt=np.full(4, .25), scalars=np.ones((4, 4)), condition_id=np.full(4, 33), start=STARTS[::-1])
    candidate = tmp_path / 'candidate.py'
    candidate.write_text(PERSIST + '''
def fit(train):
    import socket
    try:
        socket.socket()
    except PermissionError:
        pass
    else:
        raise AssertionError('network accessible')
    assert len(train) == 4
    for sample in train:
        assert set(sample) == {'data_in', 'data_out', 'static_fields', 'scalars', 'dt'}
        assert sample['data_out'].shape == (64, 3, 4, 3)
        assert sample['data_in'].dtype == sample['data_out'].dtype == sample['static_fields'].dtype == np.float32
        assert sample['scalars'].tolist() == [11, 12, 13, 14] and sample['dt'] == .25
    global fitted
    fitted = True
original = rollout
def rollout(*args):
    assert fitted
    return original(*args)
''')
    out = tmp_path / 'out.npz'
    subprocess.run([sys.executable, HERE/'predict.py', '--candidate', candidate, '--inputs', inputs,
                    '--train-pool', train, '--order', order, '--train-size', '1', '--run-label', 'tiny',
                    '--out', out], check=True)
    with np.load(out) as data:
        np.testing.assert_array_equal(data['pred'], np.repeat(frames[:, -1:, ..., :2], 64, 1).astype('float16'))
        assert data['start'].tolist() == list(STARTS)
        assert json.loads(str(data['meta_json']))['timing']['p95_seconds'] > 0
    timing = tmp_path/'timing.json'
    subprocess.run([sys.executable, HERE/'predict.py', '--timing', '--candidate', candidate, '--inputs', inputs,
                    '--train-pool', train, '--order', order, '--train-size', '1', '--run-label', 'tiny',
                    '--out', timing], check=True)
    clock = json.loads(timing.read_text())
    assert clock['window'] == dict(condition_id=33, start=0, dt=.25)
    assert len(clock['samples_s']) == 20 and clock['run_label'] == 'tiny' and clock['median_s'] > 0


@pytest.mark.skipif(not shutil.which('autosim'), reason='AutoSim CLI not installed')
def test_real_evaluate(splits, tmp_path):
    app = tmp_path/'app'
    build(*splits, 1, app)
    candidate = tmp_path/'persist.py'
    candidate.write_text(PERSIST)
    result = subprocess.run(['autosim', 'evaluate', '--app', app, '--datasets', DATASET, '--program', candidate],
                            capture_output=True, text=True)
    assert result.returncode == 0, (result.stdout, result.stderr)
    ev = json.loads(result.stdout)['evaluation']
    with np.load(splits[1]) as data:
        fields = np.stack([data[key][0] for key in FIELDS], axis=-1).astype('float64')
        sample = {'static_fields': data['solid_mask'][0, ..., None], 'scalars': data['inflow_speed']}
        expected = np.mean([main_vrmse(np.repeat(fields[start+3:start+4], 64, 0), fields[start+4:start+68],
                                       sample, {}) for start in STARTS])
    assert ev['objectiveScore'] == pytest.approx(expected)


@pytest.mark.parametrize('agent', MODELS)
def test_config(agent, tmp_path):
    (tmp_path/'.claude').mkdir()
    shutil.copy(RUNNER/'claude-settings.json', tmp_path/'.claude/settings.json')
    harness, model = configure(agent, 'us-west-2', 'high', tmp_path, tmp_path)
    yaml = (tmp_path/'agent.yaml').read_text()
    assert f'harness: {harness}' in yaml and model in yaml and 'AWS_CONTAINER_CREDENTIALS_RELATIVE_URI' in yaml
    if harness == 'codex':
        config = tomllib.loads((tmp_path/'.codex/config.toml').read_text())
        assert config['model'] == model and config['service_tier'] == 'ultrafast'
        assert config['model_providers'][config['model_provider']]['aws']['region'] == 'us-west-2'
    else:
        assert json.loads((tmp_path/'.claude/settings.json').read_text())['env']['ANTHROPIC_MODEL'] == model


def test_telemetry(tmp_path):
    (tmp_path/'call_usage.jsonl').write_text('{"inputTokens":14,"cachedInputTokens":4,"outputTokens":5}\n')
    (tmp_path/'trace.jsonl').write_text('{"iteration":1,"timingMs":{"agent":10,"eval":7}}\n')
    report = telemetry(tmp_path)
    assert report['tokens'] == {'cachedInput': 4, 'uncachedInput': 10, 'output': 5}
    assert report['iterationTimesMs'][0]['eval'] == 7


def test_e6_objective():
    from metric import e6
    rng = np.random.default_rng(0)
    ny, nx = 12, 20
    solid = np.zeros((ny, nx), bool)
    solid[2:5, 4:7] = True
    sample = {'static_fields': solid[..., None].astype('f4'), 'scalars': np.array([20.])}
    truth = rng.normal(size=(64, ny, nx, 3)) * ~solid[None, ..., None]
    assert e6(truth, truth, sample, None) == 0.
    frozen = np.repeat(truth[:1], 64, 0)
    score = e6(frozen, truth, sample, None)
    assert score > main_vrmse(frozen, truth, sample, None) + 0.75 - 1e-9  # KE term capped at 3 decades
