import numpy as np
import pytest

from cfd.assemble_v2 import assemble
from cfd.run_scenario_v2 import FIELDS, generate
from cfd.scenarios_v2 import SCALARS, manifest
from cfd.signals_v2 import classify
from cfd.solver_v2 import Grid, geometry
from pilot.analyze import order, summarize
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
    records = [generate(params(0), Grid(1.5), frames=16, smoke=True) for _ in range(2)]
    np.testing.assert_array_equal(records[0]['pressure'], records[1]['pressure'])
    assert summarize(records[0])['max_flux_residual'] < .001
    for key in FIELDS:
        assert not records[0][key][:, records[0]['solid_mask'].astype(bool)].any()


def test_split_contract(tmp_path):
    size, shape = 4, (3, 5)
    case = {key: np.zeros((size, *shape), np.float32) for key in FIELDS}
    case.update(params(0), cd=np.ones(size), cl=np.zeros(size), dt=.02, stationary=True,
                solid_mask=np.zeros(shape, np.float32), flow_class='steady', smoke=False)
    directory = tmp_path/'train_pool'
    directory.mkdir()
    np.savez(directory/'0000.npz', **case)
    assemble(tmp_path, tmp_path, 'train_pool', 1, size)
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


def test_resolved_sinusoid():
    signal = np.tile(np.sin(.2*2*np.pi*np.arange(1024)*.25)[:, None], (1,4))
    assert classify(signal, .25) == 'periodic'
    assert classify(.005*signal, .25) == 'weak'
    assert classify(signal*0, .25) == 'steady'
    assert order((1/1.5)**2, .25, (1/3)**2) == pytest.approx(2.)
