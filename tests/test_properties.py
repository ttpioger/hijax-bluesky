"""Test 5: properties of the JAX code. No BlueSky data is compared here.

Only the scenarios and the actions come from the golden files. Results
measured on 2026-12-02 (jax 0.12.1, CPU, float64):

- ``vmap`` = loop: same bits, 4 episodes, 300 decisions.
- More or less padding (aircraft, areas, area vertices, sector vertices):
  same bits for the real aircraft, full episodes.
- A finished aircraft and a padding aircraft change nothing for the others:
  same bits.
- SA (intruders on routes): ``vmap`` = loop, more padding (aircraft, route
  waypoints): same bits; a step after the end changes nothing.
- ``jit`` = eager: counters and flags equal; the state differs by round-off.
  The limits are those of test 3 (``test_episode_ma.JIT_LIMIT``).

Each call of a ``jit`` function gets a new action array. Do not change a NumPy
array in place after you gave it to a ``jit`` function and before you read the
result: the result can be wrong (measured in the work for this test).
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hijax_bluesky import env, scenario_np
from replay import setup
from tree_checks import differences, merge

FOUR = ["ma_n10_seed0_random.npz", "ma_n10_seed1_noisy_goal.npz", "ma_n10_seed2_random.npz",
        "ma_n20_seed0_random.npz"]
# round-off limits of test 3 for jit against eager, by field of ``Aircraft``
JIT_LIMIT = {"lat": 3e-12, "lon": 4e-12, "hdg": 1.5e-10, "tas": 1e-10, "cas": 1e-10, "ax": 2e-15,
             "selspd": 1e-10, "ap_trk": 1.5e-10, "distflown": 1e-7}


def load(golden, name):
    d = golden(name)
    return {k: d[k] for k in d.files}


def actions_of(d, t, n_slots):
    """Give a new action array [n_slots, 2] of decision ``t``. Absent aircraft get 0.

    An SA file has one action per decision: that of aircraft 0.
    """
    a = np.zeros((n_slots, 2))
    if t < d["actions"].shape[0]:
        if d["actions"].ndim == 2:
            a[0] = d["actions"][t]
        else:
            a[:d["actions"].shape[1]] = np.nan_to_num(d["actions"][t])
    return a


def run(d, n_decisions=None, **sizes):
    """Fly the episode with ``jit``. Give the list of ``(state, events, done)`` and the scenario."""
    sc, params, _ = setup(d, **sizes)
    step = jax.jit(partial(env.step, params=params))
    state, out = env.reset(sc, params), []
    for t in range(n_decisions or d["actions"].shape[0]):
        state, events, done = step(state, sc, actions_of(d, t, sc.ac_mask.shape[0]))
        out.append((state, events, done))
    return out, sc, params


def test_step_without_jit_takes_numpy_scenario(golden):
    """``env.step`` in plain JAX with NumPy scenario arrays (an error before 2026-12-02)."""
    d = load(golden, "ma_n10_seed0_random.npz")
    sc, params, _ = setup(d)
    assert isinstance(sc.sector, np.ndarray)
    state = env.reset(sc, params)
    action = actions_of(d, 0, sc.ac_mask.shape[0])
    got = env.step(state, sc, action, params)
    want = jax.jit(partial(env.step, params=params))(state, sc, action)
    assert float(got[0].time) == 10.0
    diff = differences(got, want)
    assert all(v <= JIT_LIMIT.get(k.split(".")[-1], 1e-9) for k, v in diff.items()), diff


def test_jit_is_eager(golden):
    d = load(golden, "ma_n10_seed0_random.npz")
    sc, params, _ = setup(d)
    step = jax.jit(partial(env.step, params=params))
    eager = jitted = env.reset(sc, params)
    worst = {}
    for t in range(6):
        action = actions_of(d, t, 20)
        jitted, ev_j, done_j = step(jitted, sc, action)
        before = eager
        eager = env.apply_action(eager, sc, action, params)
        for _ in range(params.action_frequency):
            eager, _ = env.substep(eager, sc, params)
        eager, ev_e, done_e = env.end_decision(before, eager, sc, params)
        merge(worst, differences((jitted, ev_j, done_j), (eager, ev_e, done_e)))
    names = {k.rsplit(".", 1)[-1]: v for k, v in worst.items()}
    over = {k: v for k, v in names.items() if v > JIT_LIMIT.get(k, 0.0)}
    assert not over, f"jit against eager, above the limit: {over}"


def test_vmap_is_loop(golden):
    data = [load(golden, name) for name in FOUR]
    scs, params = [setup(d)[0] for d in data], setup(data[0])[1]
    pool = scenario_np.stack(scs)
    step = jax.jit(partial(env.step, params=params))
    vstep = jax.jit(jax.vmap(partial(env.step, params=params)))
    stack = lambda trees: jax.tree.map(lambda *x: jnp.stack(x), *trees)

    states = [env.reset(sc, params) for sc in scs]
    vstate = jax.vmap(partial(env.reset, params=params))(pool)
    assert not differences(vstate, stack(states))
    worst = {}
    for t in range(300):
        action = np.stack([actions_of(d, t, 20) for d in data])
        outs = [step(s, sc, a) for s, sc, a in zip(states, scs, action)]
        states = [o[0] for o in outs]
        vout = vstep(vstate, pool, action)
        vstate = vout[0]
        merge(worst, differences(vout, stack(outs)))
    assert not worst, f"vmap against loop: {worst}"
    assert all(bool(o[2].episode) for o in outs), "the episodes did not end"


@pytest.mark.parametrize("name", ["ma_n10_seed1_noisy_goal.npz", "ma_n20_seed0_random.npz"])
def test_padding_changes_nothing(golden, name):
    d = load(golden, name)
    n = d["lat"].shape[1]
    exact = dict(n_aircraft=n, n_areas=len(d["sc_obstacle_nvert"]),
                 n_area_vertices=int(max(d["sc_obstacle_nvert"])),
                 n_sector_vertices=len(d["sc_sector"]))
    big = dict(n_aircraft=33, n_areas=13, n_area_vertices=11, n_sector_vertices=29)
    want, _, _ = run(d)
    assert bool(want[-1][2].episode)

    def real(x):
        """Keep the real aircraft of the per-aircraft leaves."""
        return x[:n] if x.ndim == 1 else x

    for label, sizes in (("exact", exact), ("big", big)):
        got, sc, _ = run(d, **sizes)
        worst = {}
        for (s, ev, dn), (s0, ev0, dn0) in zip(got, want):
            merge(worst, differences((s.ac, s.metrics, s.alive, s.outside, s.time, ev, dn),
                                     (s0.ac, s0.metrics, s0.alive, s0.outside, s0.time, ev0, dn0),
                                     select=real))
            assert not np.asarray(s.alive)[n:].any(), "a padding aircraft is alive"
        assert not worst, f"{label} sizes against the default sizes: {worst}"


def test_finished_and_padding_aircraft_change_nothing(golden):
    d = load(golden, "ma_n10_seed1_noisy_goal.npz")
    n = d["lat"].shape[1]
    done_rows = np.flatnonzero((d["terminated"] == 1).any(axis=1))
    t0 = int(done_rows[0]) + 1                      # first decision after a goal capture
    hist, sc, params = run(d, t0)
    start = hist[-1][0]
    alive = np.asarray(start.alive)
    gone = ~alive
    assert gone[:n].any() and alive.sum() >= 2 and gone[n:].all()

    # put each aircraft that does not fly on the first flying aircraft, with other values
    first = int(np.flatnonzero(alive)[0])
    ac = start.ac
    moved = start._replace(ac=ac._replace(
        lat=jnp.where(gone, ac.lat[first], ac.lat), lon=jnp.where(gone, ac.lon[first], ac.lon),
        hdg=jnp.where(gone, 123.0, ac.hdg), tas=jnp.where(gone, 99.0, ac.tas),
        cas=jnp.where(gone, 98.0, ac.cas), selspd=jnp.where(gone, 70.0, ac.selspd),
        ap_trk=jnp.where(gone, 200.0, ac.ap_trk)))
    step = jax.jit(partial(env.step, params=params))
    rng = np.random.default_rng(0)
    a_state, b_state = start, moved
    worst = {}
    n_steps = min(40, d["actions"].shape[0] - t0)
    for t in range(t0, t0 + n_steps):
        flying = np.asarray(a_state.alive)
        action = actions_of(d, t, 20)
        other = np.where(flying[:, None], action, rng.uniform(-1, 1, action.shape))
        a_state, a_ev, a_done = step(a_state, sc, action)
        b_state, b_ev, b_done = step(b_state, sc, other)
        # the aircraft that flew in this decision get the same values
        merge(worst, differences(
            (a_state.ac, a_state.metrics, a_state.alive, a_ev, a_done.terminated, a_done.truncated),
            (b_state.ac, b_state.metrics, b_state.alive, b_ev, b_done.terminated, b_done.truncated),
            select=lambda x: x[flying]))
        assert not differences((a_state.time, a_done.episode), (b_state.time, b_done.episode))
        # the aircraft that did not fly keep their state, their counters and give no event
        merge(worst, differences((b_state.ac, b_state.metrics), (moved.ac, moved.metrics),
                                 select=lambda x: x[gone]))
        assert not any(np.asarray(x)[gone].any() for x in b_ev)
    assert n_steps >= 10 and np.asarray(a_state.alive).any()
    assert not worst, f"differences: {worst}"


def test_step_after_the_end_changes_nothing(golden):
    d = load(golden, "ma_n10_seed1_noisy_goal.npz")
    hist, sc, params = run(d)
    state, _, done = hist[-1]
    assert bool(done.episode)
    step = jax.jit(partial(env.step, params=params))
    again, events, done2 = step(state, sc, np.ones((20, 2)))
    assert not differences(again, state)
    assert not any(np.asarray(x).any() for x in events)
    assert not np.asarray(done2.terminated).any() and not np.asarray(done2.truncated).any()
    assert bool(done2.episode)


SA_THREE = ["sa_seed0_noisy_goal.npz", "sa_seed1_random.npz", "sa_seed2_straight.npz"]


def test_sa_vmap_is_loop(golden):
    data = [load(golden, name) for name in SA_THREE]
    scs, params = [setup(d)[0] for d in data], setup(data[0])[1]
    pool = scenario_np.stack(scs)
    step = jax.jit(partial(env.step, params=params))
    vstep = jax.jit(jax.vmap(partial(env.step, params=params)))
    stack = lambda trees: jax.tree.map(lambda *x: jnp.stack(x), *trees)

    states = [env.reset(sc, params) for sc in scs]
    vstate = jax.vmap(partial(env.reset, params=params))(pool)
    assert not differences(vstate, stack(states))
    worst = {}
    for t in range(300):
        action = np.stack([actions_of(d, t, 20) for d in data])
        outs = [step(s, sc, a) for s, sc, a in zip(states, scs, action)]
        states = [o[0] for o in outs]
        vout = vstep(vstate, pool, action)
        vstate = vout[0]
        merge(worst, differences(vout, stack(outs)))
    assert not worst, f"vmap against loop: {worst}"
    assert all(bool(o[2].episode) for o in outs), "the episodes did not end"
    assert all(not np.asarray(o[0].alive).any() for o in outs)


def test_sa_padding_changes_nothing(golden):
    d = load(golden, "sa_seed1_noisy_goal.npz")
    n = d["lat"].shape[1]
    exact = dict(n_aircraft=n, n_areas=len(d["sc_obstacle_nvert"]),
                 n_area_vertices=int(max(d["sc_obstacle_nvert"])),
                 n_sector_vertices=len(d["sc_sector"]),
                 n_route_waypoints=int(max(d["sc_route_nwp"])) - 1)
    big = dict(n_aircraft=33, n_areas=13, n_area_vertices=11, n_sector_vertices=29,
               n_route_waypoints=7)
    want, _, _ = run(d)
    assert bool(want[-1][2].episode) and bool(want[-1][2].terminated[0])
    real = lambda x: x[:n] if x.ndim == 1 else x
    for label, sizes in (("exact", exact), ("big", big)):
        got, sc, _ = run(d, **sizes)
        worst = {}
        for (s, ev, dn), (s0, ev0, dn0) in zip(got, want):
            merge(worst, differences(
                (s.ac, s.lnav, s.metrics, s.alive, s.outside, s.time, ev, dn),
                (s0.ac, s0.lnav, s0.metrics, s0.alive, s0.outside, s0.time, ev0, dn0),
                select=real))
            assert not np.asarray(s.alive)[n:].any(), "a padding aircraft is alive"
        assert not worst, f"{label} sizes against the default sizes: {worst}"


def test_sa_step_after_the_end_changes_nothing(golden):
    d = load(golden, "sa_seed1_noisy_goal.npz")
    hist, sc, params = run(d)
    state, _, done = hist[-1]
    assert bool(done.episode) and not np.asarray(state.alive).any()
    step = jax.jit(partial(env.step, params=params))
    again, events, done2 = step(state, sc, np.ones((20, 2)))
    assert not differences(again, state)
    assert not any(np.asarray(x).any() for x in events)
    assert not np.asarray(done2.terminated).any() and not np.asarray(done2.truncated).any()
    assert bool(done2.episode)
