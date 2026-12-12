import numpy as np
import pytest
import importlib.util
from pathlib import Path
import sys

from time_baseline import benchmark
from timing_merge import BASELINES, NETWORKS, merge
from timing_protocol import measure, window
from make_inputs import make_inputs
from report import hypotheses
from synthetic import fixture


def test_window_and_protocol(tmp_path):
    path = tmp_path/'inputs.npz'
    np.savez(path, frames=np.zeros((2, 4, 4, 5, 3)), solid_mask=np.zeros((2, 4, 5)),
             scalars=np.ones((2, 4)), condition_id=[7, 5], start=[24, 0], dt=[.02, .01])
    args, case = window(path)
    assert args[0].shape == (4, 4, 5, 3) and case == dict(condition_id=5, start=0, dt=.01)
    record = benchmark('persistence', path)
    assert record['median_s'] > 0 and record['first_call_s'] > 0
    calls, fences, downloads = [], [], []
    clock = measure('fixture', 'cuda', case, 1., 2., lambda: calls.append(None), fences.append, downloads.append, 'fixture')
    assert (len(calls), len(fences), len(downloads)) == (21, 21, 1)
    np.testing.assert_allclose([clock['median_s'], clock['p95_s']], np.percentile(clock['samples_s'], [50, 95]))


def test_merge():
    clock = measure('autosim', 'cpu', dict(condition_id=384, start=0, dt=.01), .1, 0., lambda: None)
    machine = dict(instance_type='fixture', cpu_model='fixture', gpu_model=None)
    cpu = [dict(clock, method=name, hardware=machine) for name in (*BASELINES, *NETWORKS, 'autosim')]
    gpu = [dict(clock, method=name, device='cuda', gpu_count=1, cpu_threads=None,
                hardware=dict(machine, gpu_model='fixture')) for name in (*NETWORKS, 'xlb')]
    merged = merge([cpu, gpu], 'fno')
    assert len(merged['records']) == 15
    assert hypotheses({}, merged)['H4']['nn_gpu_over_autosim_cpu'] == 1.
    with pytest.raises(ValueError, match='missing benchmarks'):
        merge([cpu, gpu[:-1]], 'fno')
    with pytest.raises(ValueError, match='duplicate'):
        merge([cpu, gpu, cpu[0]], 'fno')
    with pytest.raises(ValueError, match='unmatched'):
        merge([cpu, gpu[:-1], dict(gpu[-1], window=dict(clock['window'], dt=.02))], 'fno')


@pytest.mark.parametrize('method', ['analog', 'pod'])
def test_fit_and_rollout(method, tmp_path):
    train, val, inputs, order = (tmp_path/name for name in ('train.npz', 'val.npz', 'inputs.npz', 'order.json'))
    np.savez(train, **fixture([4, 7]))
    np.savez(val, **fixture([10]))
    order.write_text('[7,4]')
    make_inputs(val, inputs)
    record = benchmark(method, inputs, train, val if method == 'pod' else None, 1, order)
    assert record['train_condition_ids'] == [7] and record['window']['condition_id'] == 10
    assert record['method'] == method and record['setup_s'] > 0 and record['median_s'] > 0


def test_submission_graph(monkeypatch):
    spec = importlib.util.spec_from_file_location('jobs', Path(__file__).resolve().parents[2]/'scripts/exp_jobs.py')
    jobs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jobs)
    monkeypatch.setattr(jobs, 'outputs', lambda: dict(DataBucketName='bucket', CpuQueueArn='cpu', GpuQueueArn='gpu',
                        OutExpToolsJobDef='tools', OutXlbJobDef='xlb', OutNnJobDef='nn', OutAutoSimProgramJobDef='program'))
    calls = []
    def submit(name, queue, definition, env, depends):
        calls.append((queue, definition, env, depends, jobs.OPTS['vcpus']))
        return name
    monkeypatch.setattr(jobs, 'submit', submit)
    def command(name, *args):
        monkeypatch.setattr(sys, 'argv', ['jobs', name, 'e5', *args])
        jobs.main()
        return calls[-1]
    assert command('timing-cpu', '--method', 'pod', '--train-size', '38')[2]['TRAIN_SIZE'] == 38
    assert command('timing-nn', '--model', 'fno', '--label', 'best')[4] == 8
    assert command('timing-autosim', '--label', 'best', '--train-size', '38', '--candidate', 's3://b/c')[1] == 'program'
    assert command('timing-xlb', '--upstream-h', '8')[3] == ['e5-time-xlb-state']
    assert calls[-2][2]['OUT_KEY'] == calls[-1][2]['SOURCE_KEY']
    assert command('timing-merge', '--model', 'fno')[2]['OUT_URI'] == command('report', '--with-timing')[2]['TIMING_URI']
