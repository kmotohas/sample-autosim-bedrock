import json

import numpy as np

from cfd.assemble import assemble
from cfd.run_scenario import generate
from cfd.scenarios import RANGES, scenario
from cfd.solver import NX, NY, Tunnel, geometry


def test_latin_hypercube():
    cases = [scenario(index, 8, 7) for index in range(8)]
    assert cases == [scenario(index, 8, 7) for index in range(8)]
    for key, (low, high) in RANGES.items():
        assert sorted(int(8*(case[key]-low)/(high-low)) for case in cases) == list(range(8))


def test_flat_back_and_mass():
    params = scenario(0, 1, 0) | {'slant_angle': 0.}
    tunnel = Tunnel(params)
    assert tunnel.solid[:, 59].sum() == 12
    assert not tunnel.solid[0].any()
    assert geometry(params | {'slant_angle': 40.}).sum() < tunnel.solid.sum()
    for _ in range(400):
        force = tunnel.step()
    rho, ux, uy = tunnel.moments()
    assert abs(rho[~tunnel.solid].mean()-1) < 0.02
    assert np.isfinite([rho, ux, uy]).all() and np.isfinite(force).all()
    assert not ux[tunnel.solid].any() and not uy[tunnel.solid].any()


def test_assemble_round_trip(tmp_path):
    cases = tmp_path/'cases'
    cases.mkdir()
    for index in (1, 0):
        data = generate(scenario(index, 2, 1), warmup=2, stride=1)
        np.savez(cases/f'{index}.npz', **data)
    assemble(cases, tmp_path/'out.npz', tmp_path/'draft.json')
    with np.load(tmp_path/'out.npz') as dataset:
        assert dataset['velocity_x'].shape == (2,40,NY,NX)
        assert dataset['solid_mask'].shape == (2,NY,NX)
        np.testing.assert_allclose(dataset['inflow_speed'][0], scenario(0,2,1)['inflow_speed'])
        np.testing.assert_allclose(dataset['mean_cd'][0], data['cd'].mean())
        assert np.all(dataset['dt'] > 0)
    assert json.loads((tmp_path/'draft.json').read_text())['schema'] == 'autosim-problem/1'


def test_hardest_corner_stays_stable():
    """Fastest inflow (highest Re), lowest clearance, flat roof: the case that blew up at Re 600."""
    import numpy as np
    from cfd.run_scenario import generate
    from cfd.scenarios import RANGES, RE_PER_SPEED
    speed = RANGES["inflow_speed"][1]
    data = generate(dict(inflow_speed=speed, slant_angle=0.0, ground_clearance=RANGES["ground_clearance"][0],
                         reynolds_number=RE_PER_SPEED * speed))
    assert np.isfinite(data["velocity_x"]).all() and np.isfinite(data["velocity_y"]).all()
