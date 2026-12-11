"""Production wiring: upstream gate cases, gate decision, XLB archives accepted by an explicit ID."""

import json

import numpy as np
import pytest

from sim.cfd.assemble_v2 import assemble
from sim_xlb import upstream
from sim_xlb.design import version


def test_upstream_cases_match_production_geometry():
    assert len(upstream.CASES) == 6
    for index, (angle, h) in enumerate(upstream.CASES):
        case = upstream.case(index)
        assert case.collision == 'kbc' and case.height == 5. and case.reynolds == 1500.
        assert case.front == pytest.approx(.6*h) and case.length == pytest.approx(case.front+5.2)
        assert case.angle == angle and abs(case.dx - .6/48) < 1e-12


def test_upstream_report_picks_shortest_passing_distance(tmp_path):
    values = {2: (1.05, 1.0), 8: (1.005, 1.004), 16: (1., 1.)}
    for index, (angle, h) in enumerate(upstream.CASES):
        st, cd = values[h]
        (tmp_path/f'{index:04d}.json').write_text(json.dumps(dict(angle=angle, upstream_h=h, st=.25*st, cd=2*cd, cl=1.)))
    result = upstream.report(tmp_path)
    assert result['complete'] and result['chosen_upstream_h'] == 8


def _child(path, ident, solver, design, frames=3):
    shape = (4, 6)
    fields = {key: np.zeros((frames, *shape), 'f4') for key in ('velocity_x', 'velocity_y', 'pressure')}
    np.savez(path, **fields, solid_mask=np.zeros(shape, 'f4'), inflow_speed=10., slant_angle=0.,
             ground_clearance=.3, reynolds_number=600., dt=.01, condition_id=ident, flow_class='periodic',
             cd=np.ones(frames), cl=np.zeros(frames), stationary=True, smoke=False,
             solver_version=solver, design_version=design)


def test_assemble_accepts_only_the_named_solver(tmp_path):
    solver, design = 'xlb-test-kbc', version(16)
    (tmp_path/'raw'/'val').mkdir(parents=True)
    offset = 384  # val follows train_pool
    for index in range(2):
        _child(tmp_path/'raw'/'val'/f'{index:04d}.npz', offset+index, solver, design)
    assemble(tmp_path/'raw', tmp_path/'out', 'val', size=2, frames=3, solver_id=solver, design_id=design)
    with np.load(tmp_path/'out'/'val.npz') as data:
        assert data['condition_id'].tolist() == [384, 385]
    with pytest.raises(ValueError, match='solver_version'):
        assemble(tmp_path/'raw', tmp_path/'out2', 'val', size=2, frames=3)
