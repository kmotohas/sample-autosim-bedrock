"""Input isolation and restart comparison against an uninterrupted fine solver."""
import numpy as np
import pytest
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from baselines.coarse_lbm import CoarseLBM, Grid, PhysicalTunnel
from data import SCALARS, inputs
from make_inputs import make_inputs
from synthetic import fixture
from report import NETWORKS, report


def test_projection(tmp_path):
    truth, out = tmp_path/'split.npz', tmp_path/'split_inputs.npz'
    data = fixture([12, 2])
    np.savez(truth, **data, cd=np.arange(140))
    make_inputs(truth, out)
    with inputs(out) as windows:
        assert windows['condition_id'].tolist() == [2]*4+[12]*4
        assert windows['frames'].shape[1] == 4
        np.testing.assert_equal(windows['frames'][1, ..., 0], data['velocity_x'][1, 24:28])
    with pytest.raises(ValueError, match='inputs-only'), inputs(truth):
        pass


@pytest.mark.parametrize('variant', ['eq', 'neq'])
def test_restart(variant):
    scalars = np.array([10., 25., .15, 500.])
    fine = PhysicalTunnel(dict(zip(SCALARS, scalars)), Grid(resolution=1.))
    dt = fine.grid.dx * fine.speed / scalars[0]
    snapshots = []
    for index in range(20):
        fine.step()
        if index >= 12:
            snapshots.append(np.stack(fine.measure(10., .15)[0], axis=-1))
    history, reference = np.stack(snapshots[:4]), np.stack(snapshots[4:])[..., :2]
    pred = np.stack(list(CoarseLBM(variant, .5).rollout(history, fine.solid, scalars, dt, 4)))
    error = np.sqrt(np.mean((pred[:, ~fine.solid]-reference[:, ~fine.solid])**2, axis=(1, 2)))
    print(f'{variant} restart fluid velocity RMSE (m/s): {error.tolist()}')
    assert np.isfinite(pred).all() and np.all(pred[:, fine.solid] == 0) and np.max(error) < 2


def test_report(tmp_path):
    root, out = tmp_path/'metrics', tmp_path/'report'
    for size, splits in [(38, ['test_id']), (384, ['val', 'test_id', 'test_ood_slant', 'test_ood_speed'])]:
        for split in splits:
            for method in ('autosim', *NETWORKS):
                for seed in range(3):
                    run = str(seed)
                    path = root/str(size)/method/run/split/'metrics.json'
                    path.parent.mkdir(parents=True)
                    main = 1 + .1*(method != 'autosim')
                    rows = [dict(condition_id=key, main=main, short=1., unclipped=dict(vrmse_t=[main]*64,
                                 duration=.5, temporal_change_log10=0., k_log10=0.)) for key in (1, 2, 3)]
                    path.write_text(json.dumps(dict(meta=dict(method=method, run_label=run, timing=dict(median_s=.1)), per_condition=rows)))
    result = report(root, out, dict(steps=64, repetitions=20, batch_size=1, gpu_count=1, cpu_threads=8, hardware='fixture',
                                   nn_gpu_median_s=.01, autosim_cpu_median_s=.2, condition_timings=dict(
                                       nn_gpu={'1': .009, '2': .011}, autosim_cpu={'1': .18, '2': .22})))
    assert result['hypotheses']['H1']['accepted'] and result['hypotheses']['H2']['network'] == NETWORKS[0]
    assert 'holm_p' in result['hypotheses']['H4'] and len(list(out.glob('*.png'))) == 7
    assert json.loads((out/'report.json').read_text())['descriptive_ranks']


def test_container_dispatch(tmp_path, monkeypatch):
    module = Path(__file__).resolve().parents[2]/'containers/exp-tools/entry.py'
    spec = importlib.util.spec_from_file_location('exp_entry', module)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    store = tmp_path/'objects'
    store.mkdir()
    np.savez(store/'truth.npz', **fixture([1]))
    class LocalObjects:
        def download_file(self, bucket, key, path):
            shutil.copyfile(store/key, path)
        def upload_file(self, path, bucket, key):
            shutil.copyfile(path, store/key)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    for tool, env in [('make_inputs', dict(TRUTH_URI='s3://local/truth.npz', OUT_URI='s3://local/input.npz')),
                      ('baseline', dict(INPUT_URI='s3://local/input.npz', METHOD='persistence', OUT_URI='s3://local/pred.npz')),
                      ('score', dict(TRUTH_URI='s3://local/truth.npz', PRED_URI='s3://local/pred.npz', OUT_URI='s3://local/metrics.json'))]:
        root = tmp_path/tool
        root.mkdir()
        entry.dispatch(dict(TOOL=tool, **env), LocalObjects(), root)
    assert len(json.loads((store/'metrics.json').read_text())['per_window']) == 4


def test_hybrid_training():
    torch = pytest.importorskip('torch')
    from baselines.hybrid import Hybrid, train
    torch.set_num_threads(1)
    model = Hybrid(42, 'cpu', .5)
    class TinyCoarse:
        def rollout(self, history, mask, scalars, dt, horizon=64):
            return iter([history[-1, ..., :2]]*horizon)
    model.coarse = TinyCoarse()
    training, val = fixture([4]), fixture([9])
    result = train(model, training, val, 2, 42)
    assert result['selected_epoch'] == 1+np.argmin(result['validation_main'])
    assert model.net[-1].weight.abs().sum().item() > 0


def test_nn_with_inputs_only(tmp_path):
    pytest.importorskip('torch')
    nn_root = Path(__file__).resolve().parents[2]/'exp_nn'
    for split, ids in [('train_pool', [1]), ('val', [2]), ('test_id', [3])]:
        np.savez(tmp_path/(split+'.npz'), **fixture(ids))
    isolated = tmp_path/'isolated'
    isolated.mkdir()
    make_inputs(tmp_path/'test_id.npz', isolated/'test_id_inputs.npz')
    subprocess.run([sys.executable, 'train.py', '--model', 'unet', '--train-size', '1', '--width', '2', '--epochs', '1',
                    '--updates-per-epoch', '1', '--batch-size', '1', '--threads', '1', '--device', 'cpu',
                    '--data-dir', str(tmp_path), '--out', str(tmp_path/'fit')], cwd=nn_root, check=True)
    subprocess.run([sys.executable, 'predict.py', '--checkpoint', str(tmp_path/'fit/best.pt'), '--split', 'test_id',
                    '--data-dir', str(isolated), '--threads', '1', '--device', 'cpu', '--run-label', 'tiny',
                    '--out', str(tmp_path)], cwd=nn_root, check=True)
    with np.load(tmp_path/'predictions/unet/tiny/test_id.npz') as pred:
        assert pred['pred'].shape == (4, 64, 8, 20, 2) and pred['start'].tolist() == [0, 24, 48, 72]
