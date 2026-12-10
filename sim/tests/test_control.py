import numpy as np
import pytest

from cfd.solver import Tunnel, equilibrium
from pilot.control import CylinderTunnel, REFERENCE, evaluate


def test_cylinder_reynolds_and_seed():
    tunnel = CylinderTunnel(100, 'regularized')
    rows, cols = np.where(tunnel.solid)
    assert np.ptp(rows)+1 == np.ptp(cols)+1 == tunnel.height == 20
    assert tunnel.height/tunnel.solid.shape[0] == pytest.approx(.1)
    assert tunnel.speed*tunnel.height/((1/tunnel.relaxation-.5)/3) == pytest.approx(100)
    assert tunnel.ramp_steps == 5000 and tunnel.pad == 40 and not tunnel.smagorinsky
    before, _, _ = tunnel.moments()
    tunnel.seed()
    after, _, vertical = tunnel.moments()
    np.testing.assert_allclose(after, before, atol=2e-7)
    assert 0 < vertical.max()/tunnel.speed <= .0201
    assert not vertical[tunnel.solid].any()
    assert tunnel.observations()[0].shape == (3,)


def test_confined_reference_profile_and_geometry():
    tunnel = CylinderTunnel(100, 'regularized', confined=True)
    assert tunnel.grid.shape == (82, 440)
    assert tunnel.fixed_walls and not tunnel.slip_floor
    rows, cols = np.where(tunnel.solid)
    assert rows.mean()+.5 == pytest.approx(40.)
    assert cols.mean()+.5-tunnel.pad == pytest.approx(40.)
    assert tunnel.profile.mean() == pytest.approx(1., abs=.0001)
    assert tunnel.profile.max() == pytest.approx(1.5, abs=.001)
    tunnel.step()
    assert tunnel.inlet_speed.shape == (82, 1)


@pytest.mark.parametrize('collision', ('regularized', 'bgk'))
def test_slip_floor_preserves_tangential_velocity(collision):
    def bottom_velocity(slip, fixed=False):
        tunnel = Tunnel.__new__(Tunnel)
        tunnel.collision, tunnel.slip_floor, tunnel.fixed_walls = collision, slip, fixed
        tunnel.solid = np.zeros((8, 20), bool)
        tunnel.f = equilibrium(np.ones((8, 20), np.float32), .01, 0.)
        tunnel.relaxation, tunnel.links = 1.9, []
        tunnel.step()
        return tunnel.moments()[1][0, 10]
    assert bottom_velocity(True) == pytest.approx(.01, abs=1e-6)
    assert bottom_velocity(False) > .01
    assert 0 < bottom_velocity(False, fixed=True) < .01


def test_reference_gate_requires_frequency_agreement_and_cycles():
    interval = .25
    times = np.arange(0., 220., interval)
    frequency, drag, _ = REFERENCE[100]
    def record(frequency, stop):
        wave = .2*np.sin(2*np.pi*frequency*times[:stop])
        return dict(interval=interval, reference='D', reynolds=100,
                    samples=np.column_stack((np.full(len(wave), drag), wave, wave, wave, wave)),
                    extrema=np.tile([1., 1., .05], (len(wave), 1)))
    result = evaluate(record(frequency, len(times)))
    assert result['passed'] and result['st'] == pytest.approx([frequency]*4, abs=.001)
    assert evaluate(record(frequency, len(times)), fixed=True)['passed']
    drifting = record(frequency, len(times))
    drifting['samples'][:,1:] *= (1+times/100)[:,None]
    assert not evaluate(drifting, fixed=True)['passed']
    with pytest.raises(ValueError, match='complete'):
        evaluate(record(frequency, 320), fixed=True)
    assert not evaluate(record(frequency, 320))['passed']
    assert not evaluate(record(1.1*frequency, len(times)))['passed']
    seed_only = record(frequency, len(times))
    seed_only['samples'][40:, 1:] = 0
    assert not evaluate(seed_only)['passed']
