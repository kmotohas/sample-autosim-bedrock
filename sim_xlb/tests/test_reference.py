import numpy as np
import pytest

from sim.cfd import assemble_v2
from sim.cfd.scenarios_v2 import design_version
from sim.cfd.solver_v2 import geometry, Grid
from sim_xlb.run_scenario import generate, restrict
from sim_xlb.tunnel import Case, Tunnel, surface
from sim_xlb.validate import evaluate, shear


def test_vehicle_outline():
    case = Case(dx=.025,angle=25.)
    xpos,ypos = (np.indices((256,96))+.5)*case.dx
    mask = geometry(dict(slant_angle=25.,ground_clearance=.25),Grid())
    np.testing.assert_array_equal(surface(case,xpos,ypos)<=0,mask.T)


@pytest.mark.parametrize('collision',['bgk','kbc'])
def test_periodic(collision):
    assert shear(collision)['passed']
    tunnel = Tunnel(Case(kind='periodic',dx=.1,height=1.,length=2.,sponge=0.,collision=collision))
    tunnel.f = tunnel.equilibrium(1+.001*np.sin(tunnel.x[:,None]).astype('f'),0.,0.)
    mass = np.asarray(tunnel.f).sum(dtype=float)
    tunnel.advance(100)
    np.testing.assert_allclose(np.asarray(tunnel.f).sum(dtype=float),mass,rtol=1e-5)


def test_uniform_road_flow():
    tunnel = Tunnel(Case(kind='empty',dx=.1,height=1.,length=2.,sponge=.4,ramp=0.))
    initial = np.array(tunnel.f)
    tunnel.advance(25)
    np.testing.assert_allclose(tunnel.f,initial,rtol=2e-5,atol=1e-7)
    expected = 25*.02*(10-1/6)
    np.testing.assert_allclose(tunnel.flux,[expected,expected],rtol=1e-4)


@pytest.mark.parametrize('index,kind,args,grid',[(9,'shear',(),[4,32]),(11,'pulse',('inlet',True),[176,48])])
def test_indexed_numerical_controls(index,kind,args,grid):
    row = evaluate(index,reduced=True)
    assert (row['collision'],row['kind'],row['args'])==('bgk',kind,args)
    assert row['grid']==grid and row['population_dtype']=='float32'
    assert row['passed'] and row['runtime']['matmul_precision']=='highest'
    if index==11:
        assert row['pad_cells']==24 and row['incident']>0
        assert 0<=row['returned']<.02*row['incident']
    else:
        assert abs(row['observed']/.02-1)<.02


def test_compiled_contractions_require_full_precision():
    tunnel = Tunnel(Case(kind='periodic',dx=1.,height=32.,length=4.,sponge=0.))
    ir = Tunnel._advance.lower(tunnel,tunnel.f,0,1,tunnel.flux).as_text()
    dots = [line for line in ir.splitlines() if 'stablehlo.dot_general' in line]
    assert len(dots)>=2 and all('precision = [HIGHEST, HIGHEST]' in line for line in dots)


def test_partial_volume():
    mask = np.array([[False,False],[False,True]])
    field = np.array([[1.,2.],[3.,400.]])
    assert restrict(field,mask,np.array([[False]])).item()==2.
    assert restrict(field,mask,np.array([[True]])).item()==0.


def test_scenario_schema(tmp_path):
    params = dict(condition_id=0,reynolds_number=200.,ground_clearance=.25,slant_angle=0.,
                  inflow_speed=10.,design_version=design_version())
    data = generate(params,refinement=1,frames=2,smoke=True)
    duplicate = generate(params,refinement=1,frames=2,smoke=True)
    for key in data: np.testing.assert_array_equal(duplicate[key],data[key])
    for key in ('velocity_x','velocity_y','pressure'):
        assert data[key].shape==(2,96,256) and data[key].dtype==np.float32
        assert not data[key][:,data['solid_mask'].astype(bool)].any()
    root = tmp_path/'train_pool'
    root.mkdir()
    np.savez(root/'0000.npz',**data)
    with pytest.raises(ValueError,match='incompatible solver_version'):
        assemble_v2.assemble(tmp_path,tmp_path/'out','train_pool',size=1,frames=2)
