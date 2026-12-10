from itertools import product
import sys

import numpy as np
import pytest

from sim_xlb import validate
from sim_xlb.report import report
from sim_xlb.tunnel import Case, Tunnel


def test_domain_matrix(monkeypatch,tmp_path,capsys):
    baseline = [('cylinder',args) for args in product((100,200),(40,80),(.05,.025))]
    baseline += [('dfg',()),('shear',())]+[('pulse',args) for args in product(('inlet','outlet'),(False,True))]
    assert validate.CASES[:28]==[(collision,kind,args) for collision in ('bgk','kbc') for kind,args in baseline]
    matrix = list(product(('bgk','kbc'),(100,200),(8,16,32),(24,48),('slip',)))
    matrix.append(('kbc',100,8,24,'freestream'))
    assert len(validate.CASES)==28+len(matrix)
    def fake_trace(case):
        st,cd,cl = validate.QU[case.reynolds]
        assert case.kind=='cylinder' and case.dx==.025 and case.reference==1. and case.height==40.
        assert case.sponge==2. and case.center[1]==20.
        assert (case.collision,case.reynolds,case.center[0],case.length-case.center[0],
                'freestream' if case.lateral_freestream else 'slip')==expected
        return dict(st=st,cd=cd,cl=cl,stationary=True,steps=2000000)
    monkeypatch.setattr(validate,'trace',fake_trace)
    for index,expected in enumerate(matrix,28):
        row = validate.evaluate(index)
        assert row['within_qu_tolerances'] and 'passed' not in row and row['effective_lups']>0
        validate.write(tmp_path/f'{index:04d}.json',row)
    report('domain',tmp_path)
    assert len(capsys.readouterr().out.splitlines())==26


def test_domain_array_offset(monkeypatch):
    monkeypatch.setenv('VALIDATE_INDEX_OFFSET','28')
    monkeypatch.setenv('AWS_BATCH_JOB_ARRAY_INDEX','24')
    monkeypatch.setattr(sys,'argv',['validate','--out','.'])
    assert validate.parser(53,domain_offset=True).index==52
    monkeypatch.setenv('AWS_BATCH_JOB_ARRAY_INDEX','25')
    with pytest.raises(SystemExit): validate.parser(53,domain_offset=True)
    monkeypatch.setattr(sys,'argv',['validate','--index','11','--out','.'])
    assert validate.parser(53,domain_offset=True).index==11


def test_freestream_lateral_velocity():
    case = Case(kind='cylinder',center=(2.,1.),reference=.4,dx=.1,length=6.,height=2.,sponge=.4,ramp=0.,
                lateral_freestream=True)
    tunnel = Tunnel(case)
    tunnel.f = tunnel.equilibrium(1.,0.,0.)
    tunnel.advance(1)
    velocity = np.asarray(tunnel.moments(tunnel.f)[1])
    col = tunnel.pad+10
    np.testing.assert_allclose(velocity[0,col,[0,-1]],case.speed/3,rtol=1e-4)
    np.testing.assert_allclose(velocity[1,col,[0,-1]],0.,atol=1e-7)
    assert abs(velocity[0,col,4])<1e-7
