"""The parameters of step P2: update time, altitude, and the vertical values of the aircraft state."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hijax_bluesky import env, kinematics, types
from hijax_bluesky.types import EnvParams
from replay import setup

RTOL = 1e-12       # round-off of float64, fixed before the first run of these tests
VERTICAL = ("alt", "vs", "selalt", "selvs")


def test_create_gives_the_vertical_values():
    ac = kinematics.create(jnp.array([52.0, 52.1]), jnp.array([4.0, 4.1]), 90.0, 150.0)
    assert ac._fields[-4:] == VERTICAL
    assert np.array_equal(ac.alt, [350.0, 350.0]) and np.array_equal(ac.selalt, ac.alt)
    assert not np.any(ac.vs) and not np.any(ac.selvs)
    high = kinematics.create(jnp.array([52.0, 52.1]), jnp.array([4.0, 4.1]), 90.0, 150.0,
                             jnp.array([350.0, 2000.0]))
    assert np.array_equal(high.alt, [350.0, 2000.0]) and np.array_equal(high.selalt, high.alt)
    assert float(high.tas[0]) == pytest.approx(float(ac.tas[0]), rel=RTOL)
    assert float(high.tas[1]) > float(high.tas[0]), "the same CAS is a higher TAS at a higher altitude"


def test_update_keeps_the_vertical_values():
    ac = kinematics.create(jnp.array([52.0, 52.1]), jnp.array([4.0, 4.1]), 90.0, 150.0)
    ac = ac._replace(vs=jnp.array([1.0, -2.0]), selalt=jnp.array([500.0, 100.0]),
                     selvs=jnp.array([3.0, 4.0]))
    new, _ = jax.jit(kinematics.substep)(ac)
    assert all(np.array_equal(getattr(new, k), getattr(ac, k)) for k in VERTICAL)


def test_altitude_of_the_state_gives_the_flight_of_the_altitude_parameter():
    ac = kinematics.create(jnp.array([52.0, 52.1, 51.9]), jnp.array([4.0, 4.1, 3.9]),
                           jnp.array([10.0, 200.0, 300.0]), jnp.array([150.0, 120.0, 160.0]))
    ac = ac._replace(selspd=jnp.array([140.0, 150.0, 160.0]), ap_trk=jnp.array([40.0, 100.0, 300.0]))
    a = b = ac
    for _ in range(30):
        a, aux_a = jax.jit(kinematics.substep)(a)                     # one altitude: 350 m
        b, aux_b = jax.jit(partial(kinematics.substep, h=None))(b)    # the altitude of each aircraft
    for x, y in zip(jax.tree.leaves((a, aux_a)), jax.tree.leaves((b, aux_b))):
        assert np.allclose(x, y, rtol=RTOL, atol=0.0)


def test_update_time_is_a_parameter(golden):
    # flight: north at the selected speed. 10 updates of 1 s and 2 updates of 5 s
    ac = kinematics.create(jnp.array([52.0]), jnp.array([4.0]), 0.0, 150.0)
    one = five = ac
    for _ in range(10):
        one, _ = kinematics.substep(one, 1.0)
    for _ in range(2):
        five, _ = kinematics.substep(five, 5.0)
    assert float(one.lon[0]) == float(five.lon[0]) == 4.0
    assert float(five.lat[0]) == pytest.approx(float(one.lat[0]), rel=RTOL)
    assert float(five.distflown[0]) == pytest.approx(float(one.distflown[0]), rel=RTOL)
    assert float(one.distflown[0]) == pytest.approx(10.0 * float(ac.tas[0]), rel=RTOL)
    # episode: the time and the flight time count ``dt`` per update
    d = golden("ma_n10_seed0_random.npz")
    sc, params, _ = setup({k: d[k] for k in d.files})
    action = np.zeros((sc.ac_mask.shape[0], 2))
    for dt, updates in ((1.0, 10), (5.0, 2), (2.5, 4)):
        p = params._replace(dt=dt, action_frequency=updates)
        state, events, _ = env.step(env.reset(sc, p), sc, action, p)
        assert float(state.time) == 10.0
        flying = np.asarray(sc.ac_mask & sc.agent_mask)
        assert np.all(np.asarray(state.metrics.flight_time)[flying] == 10.0)
        assert np.all(np.asarray(events.seconds)[flying] == 10.0)


def test_values_outside_the_model_are_errors(golden):
    d = golden("ma_n10_seed0_random.npz")
    sc, params, _ = setup({k: d[k] for k in d.files})
    for altitude in (0.0, 22.86, 3048.0, 10000.0):          # ground phase; from 10,000 ft: cruise phase
        with pytest.raises(ValueError, match="altitude"):
            env.reset(sc, params._replace(altitude=altitude))
    for altitude in (30.0, 350.0, 3000.0):
        env.reset(sc, params._replace(altitude=altitude))
    with pytest.raises(ValueError, match="dt"):
        env.reset(sc, params._replace(dt=0.0))
    # a state of good parameters, then a step with other parameters
    state, action = env.reset(sc, params), np.zeros((sc.ac_mask.shape[0], 2))
    with pytest.raises(ValueError, match="altitude"):
        env.step(state, sc, action, params._replace(altitude=0.0))
    with pytest.raises(ValueError, match="altitude"):
        env.substep(state, sc, params._replace(altitude=10000.0))
    with pytest.raises(ValueError, match="action_frequency"):
        types.check_params(EnvParams(action_frequency=0))
    assert EnvParams().dt == 1.0 and EnvParams().altitude == 350.0
