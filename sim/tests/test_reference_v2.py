from zipfile import ZipFile

import numpy as np
import pytest

from cfd.assemble_v2 import assemble
from cfd.run_scenario_v2 import FIELDS, generate
from cfd.scenarios_v2 import SCALARS, manifest
from cfd.signals_v2 import classify
from cfd.solver_v2 import Grid, PhysicalTunnel, geometry
from pilot.analyze import analyze, order, summarize
from pilot.acoustics import diagnostics
from pilot.run_pilot import params


def test_body_scales_in_metres():
    area = []
    for resolution in (1.5, 2., 3.):
        grid = Grid(resolution)
        solid = geometry(params(0), grid)
        rows, cols = np.where(solid)
        assert abs(rows.min()*grid.dx-.1) < grid.dx
        assert abs((cols.max()+1)*grid.dx-3.) < grid.dx
        area.append(solid.sum()*grid.dx**2)
    assert np.ptp(area) < .02


def test_repaired_design():
    report = manifest(Grid())
    assert not report['cross_split_shapes']
    split = report['splits']
    assert len(split['train_pool']) == 384
    assert all(416 <= row['paired_id'] < 480 for row in split['test_ood_speed'])


def test_mass_and_determinism():
    records = [generate(params(0), Grid(1.5, ramp_times=0.), frames=16, smoke=True) for _ in range(2)]
    np.testing.assert_array_equal(records[0]['pressure'], records[1]['pressure'])
    assert summarize(records[0])['max_flux_residual'] < .001
    for key in FIELDS:
        assert not records[0][key][:, records[0]['solid_mask'].astype(bool)].any()


def test_split_contract(tmp_path):
    size, shape = 4, (3, 5)
    case = {key: np.zeros((size, *shape), np.float32) for key in FIELDS}
    case.update(params(0), cd=np.ones(size), cl=np.zeros(size), dt=.02, stationary=True, solver_version=Grid().solver_version,
                solid_mask=np.zeros(shape, np.float32), flow_class='steady', smoke=False)
    directory = tmp_path/'train_pool'
    directory.mkdir()
    np.savez(directory/'0000.npz', **case)
    assemble(tmp_path, tmp_path, 'train_pool', 1, size)
    for name in ('train_pool.npz', 'forces_train_pool.npz'):
        with ZipFile(tmp_path/name) as archive:
            assert archive.comment.decode() == Grid().solver_version
    with np.load(tmp_path/'train_pool.npz') as truth:
        assert set(truth) == {*FIELDS, *SCALARS, 'solid_mask','condition_id','flow_class','dt'}
        assert truth['condition_id'].dtype == np.int64 and truth['flow_class'].dtype == '<U10'
        for key in FIELDS:
            assert truth[key].dtype == np.float32 and truth[key].shape == (1, size, *shape)
        for key in (*SCALARS, 'dt'):
            assert truth[key].dtype == np.float64 and truth[key].shape == (1,)
    with np.load(tmp_path/'forces_train_pool.npz') as force:
        assert set(force) == {'cd', 'cl', 'condition_id'}
        np.testing.assert_array_equal(force['cd'][0], case['cd'])
    np.savez(directory/'0001.npz', **dict(case, condition_id=1, solver_version='legacy'))
    with pytest.raises(ValueError, match='solver_version'):
        assemble(tmp_path, tmp_path, 'train_pool', 2, size)


def test_resolved_sinusoid():
    signal = np.tile(np.sin(.2*2*np.pi*np.arange(1024)*.25)[:, None], (1,4))
    assert classify(signal, .25) == 'periodic'
    assert classify(.005*signal, .25) == 'weak'
    assert classify(signal*0, .25) == 'steady'
    assert order((1/1.5)**2, .25, (1/3)**2) == pytest.approx(2.)


def test_external_sponge_and_ramp():
    grid = Grid(1.5, ramp_times=.01)
    tunnel = PhysicalTunnel(params(0), grid)
    assert tunnel.pad == 36 and tunnel.drive == 0
    assert (np.diff(tunnel.damping) > 0).all()
    np.testing.assert_array_equal(tunnel.solid[:, tunnel.core], geometry(params(0), grid))
    assert tunnel.solid.shape == (72, 264)
    for _ in range(tunnel.ramp_steps-1):
        tunnel.step()
        assert 0 < tunnel.drive < grid.speed
    tunnel.step()
    assert tunnel.drive == grid.speed
    fields, stats = tunnel.measure(10., .10)
    assert all(field.shape == grid.shape for field in fields)
    assert stats['pressure_sections'].shape == (4,)
    assert stats['total_mass'] > stats['mass']


def test_pilot_rejects_mixed_matrix(tmp_path):
    archive = generate(params(0), Grid(1.5), frames=16, pilot=True, smoke=True)
    archive.update(case_index=0, case_config=0, case_corner=0)
    np.savez(tmp_path/'case-00.npz', **archive)
    assert len(analyze(tmp_path)['missing']) == 29
    second = dict(archive, case_index=1, solver_version='legacy')
    np.savez(tmp_path/'case-01.npz', **second)
    with pytest.raises(ValueError, match='solver_version'):
        analyze(tmp_path)
    second['solver_version'] = archive['solver_version']
    np.savez(tmp_path/'case-01.npz', **second)
    with pytest.raises(ValueError, match='case_config'):
        analyze(tmp_path)
    np.savez(tmp_path/'case-59.npz', **archive)
    with pytest.raises(ValueError, match='unexpected pilot archives'):
        analyze(tmp_path)


def test_acoustic_power_and_phase():
    phase = 2*np.pi*.25*np.arange(512)*.25
    signals = np.tile(np.cos(phase)[:, None], (1, 11))
    signals[:, 7] = np.cos(phase+np.pi/2)
    report = diagnostics(signals, .25, 1, 1, .25, .25)
    assert report['old_band'] == pytest.approx(.5, rel=.001)
    assert report['pressure_degrees'][1] == pytest.approx(90., abs=.02)
    assert report['wake_st'][0] == pytest.approx(.25, rel=.001)
