"""Tests of the batched API with auto-reset (``batch.py``).

The reference is an explicit Python loop over the episodes with ``env.reset``
and ``env.step``. Measured on 2026-12-02 (jax 0.12.1, CPU, float64): the batch
gives the same bits as the loop.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hijax_bluesky import batch, env, scenario_np
from hijax_bluesky.types import EnvParams
from replay import setup
from tree_checks import differences

NAMES = ["ma_n10_seed0_random.npz", "ma_n10_seed1_noisy_goal.npz", "ma_n20_seed0_random.npz"]


@pytest.fixture(scope="module")
def world(golden):
    """Three recorded scenarios and one short scenario (each goal = the start point).

    In the short scenario each aircraft captures its goal in the first second.
    Thus its episode ends at the first decision.
    """
    scs = []
    for name in NAMES:
        d = golden(name)
        sc, params, _ = setup({k: d[k] for k in d.files})
        scs.append(sc)
    scs.append(scs[0]._replace(goal_lat=scs[0].start_lat, goal_lon=scs[0].start_lon))
    return scs, scenario_np.stack(scs), params


def loop_reset(key, scs, params):
    key, sub = jax.random.split(key)
    sid = int(jax.random.randint(sub, (), 0, len(scs)))
    return env.reset(scs[sid], params), sid, key


def stack(trees):
    return jax.tree.map(lambda *x: jnp.stack(x), *trees)


@pytest.mark.parametrize("make_key", [jax.random.key, jax.random.PRNGKey], ids=["key", "PRNGKey"])
def test_reset(world, make_key):
    scs, pool, params = world
    keys = jax.random.split(make_key(0), 64)
    reset = jax.jit(partial(batch.reset, params=params))
    b = reset(keys, pool)
    want = [loop_reset(k, scs, params) for k in keys]
    assert not differences(b.state, stack([w[0] for w in want]))
    assert np.array_equal(b.scenario_id, [w[1] for w in want])
    assert not differences(b.key, stack([w[2] for w in want]))
    assert set(np.asarray(b.scenario_id).tolist()) == set(range(len(scs))), "a scenario was not drawn"
    assert not np.asarray(b.state.time).any()
    assert not differences(reset(keys, pool), b), "the same keys give another result"


def test_step_with_auto_reset_is_loop(world):
    scs, pool, params = world
    n_env = 32
    keys = jax.random.split(jax.random.key(3), n_env)
    bstep = jax.jit(partial(batch.step, params=params))
    step = jax.jit(partial(env.step, params=params))
    b = batch.reset(keys, pool, params)
    ref = [loop_reset(k, scs, params) for k in keys]
    rng = np.random.default_rng(1)
    n_resets = n_continue = 0
    for t in range(12):
        action = rng.uniform(-1, 1, (n_env, 20, 2))
        b, final, events, done = bstep(b, pool, action)
        finals, outs = [], []
        for i, (state, sid, key) in enumerate(ref):
            state, ev, dn = step(state, scs[sid], action[i])
            finals.append(state)
            outs.append((ev, dn))
            if bool(dn.episode):
                assert sid == len(scs) - 1, "only the short scenario can end here"
                assert float(state.time) == 1.0 and bool(np.all(dn.terminated[:10]))
                state, sid, key = loop_reset(key, scs, params)
                n_resets += 1
            else:
                n_continue += 1
            ref[i] = (state, sid, key)
        assert not differences(final, stack(finals))
        assert not differences((events, done), stack(outs))
        assert not differences(b.state, stack([r[0] for r in ref]))
        assert np.array_equal(b.scenario_id, [r[1] for r in ref])
        assert not differences(b.key, stack([r[2] for r in ref]))
        ended = np.asarray(done.episode)
        assert not np.asarray(b.state.time)[ended].any(), "a new episode does not start at time 0"
        assert not differences(b.state, final, select=lambda x: x[~ended])
    assert n_resets >= 5 and n_continue >= 5, (n_resets, n_continue)


def test_time_limit_resets_all(world):
    scs, pool, _ = world
    params = EnvParams(time_limit=30.0)
    keys = jax.random.split(jax.random.key(5), 8)
    bstep = jax.jit(partial(batch.step, params=params))
    b = batch.reset(keys, pool, params)
    short = np.asarray(b.scenario_id) == len(scs) - 1
    zero = np.zeros((8, 20, 2))
    for t in range(3):
        b, final, events, done = bstep(b, pool, zero)
        short_now, short = short, np.asarray(b.scenario_id) == len(scs) - 1
    # the third decision ends each episode that is not a new short one
    assert np.asarray(done.episode).all()
    assert np.array_equal(np.asarray(final.time) == 30.0, ~short_now)
    assert np.array_equal(np.asarray(done.truncated).any(axis=1), ~short_now)
    assert not np.asarray(b.state.time).any()
    assert np.asarray(b.state.alive).any(axis=1).all()


def test_stack_errors(world):
    scs, _, _ = world
    with pytest.raises(ValueError, match="no scenario"):
        scenario_np.stack([])
    small = scs[0]._replace(sector=scs[0].sector[:12])
    with pytest.raises(ValueError, match="different sizes"):
        scenario_np.stack([scs[0], small])
