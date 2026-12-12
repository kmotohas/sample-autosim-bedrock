from dataclasses import asdict
import json

import numpy as np

from sim_xlb.records import Record
from sim_xlb.timing import benchmark
from sim_xlb.tunnel import Case


def test_restart_dry_run(tmp_path):
    case = Case(kind='empty', collision='kbc', dx=.1, length=2., height=1., sponge=.2)
    solver = Record(case)
    solver.advance(4)
    state = tmp_path/'state.npz'
    sample = dict(condition_id=384, start=0, dt=.01)
    np.savez(state, f=np.asarray(solver.f), flux=np.asarray(solver.flux), steps=solver.steps,
             stride=1, sample=json.dumps(sample), case=json.dumps(asdict(case)), version=solver.version)
    result = benchmark(state, dry_run=True)
    assert result['dry_run'] and result['lattice_steps'] == 64 and result['window'] == sample
    assert 'median_s' not in result
