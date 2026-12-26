"""Tests of the batched environment with observation and reward (``extras/batch_env.py``).

The reference is a Python loop over single wrappers: one ``CompetitionZooEnv``
(MA) or ``CompetitionEnv`` (SA) per episode, with a new wrapper at each reset.
The loop draws the scenario of a reset with the same key rule as the batch.

Each pool has three recorded scenarios and one short scenario (goals near the
start points, so that aircraft capture their goals in the first decisions, at
different seconds). The time limit is 80 s, so each episode ends and resets.

Measured values: see the note at ``MA_LIMIT`` / ``SA_LIMIT``.
"""

from dataclasses import replace
from functools import partial

import jax
import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("shapely")

from backend import at_least  # noqa: E402
from hijax_bluesky.extras import batch_env  # noqa: E402
from hijax_bluesky.extras.gymnasium_env import CompetitionEnv  # noqa: E402
from hijax_bluesky.extras.observations import OBS_KEYS  # noqa: E402
from hijax_bluesky.extras.zoo import METRIC_KEYS, CompetitionZooEnv  # noqa: E402
from replay import scenario_of  # noqa: E402

TIME_LIMIT = 80.0
N_ENV = 6
N_DECISIONS = 24
MA_NAMES = ["ma_n10_seed0_random.npz", "ma_n10_seed1_random.npz", "ma_n10_seed2_random.npz"]
SA_NAMES = ["sa_seed0_random.npz", "sa_seed1_random.npz", "sa_seed2_random.npz"]


def short_scenario(sc):
    """Move goal k to 5 km + 0.4 (k + 1) km from start k, on the line to the old goal."""
    agents = []
    for k, a in enumerate(sc.agents):
        s, g = np.array(a.start), np.array(a.goal)
        north = (g[0] - s[0]) * 111.2
        east = (g[1] - s[1]) * 111.2 * np.cos(np.radians(s[0]))
        f = (5.0 + 0.4 * (k + 1)) / np.hypot(north, east)
        agents.append(replace(a, goal=tuple(float(x) for x in s + f * (g - s))))
    return replace(sc, agents=agents)


def scenarios(golden, names):
    scs = []
    for name in names:
        d = golden(name)
        scs.append(scenario_of({k: d[k] for k in d.files}))
    return scs + [short_scenario(scs[0])]


class Loop:
    """One episode slot of the reference loop: a single wrapper and the reset rule of ``batch.py``."""

    def __init__(self, key, scs, make):
        self.key, self.scs, self.make = key, scs, make

    def reset(self):
        self.key, sub = jax.random.split(self.key)
        self.sid = int(jax.random.randint(sub, (), 0, len(self.scs)))
        self.env = self.make(self.scs[self.sid])
        return self.env.reset()[0]


def share_jit(make):
    """Give the wrappers of ``make``. Check that each one uses the compiled functions of the first one.

    Wrappers with equal tasks share the compiled functions (``tasks.base.compiled``).
    """
    first = []

    def make_shared(scenario):
        env = make(scenario)
        if first:
            assert env._step_fn is first[0]._step_fn and env._reset_fn is first[0]._reset_fn
        else:
            first.append(env)
        return env
    return make_shared


def track(worst, key, got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert got.shape == want.shape, (key, got.shape, want.shape)
    worst[key] = max(worst.get(key, 0.0), float(np.abs(got - want).max()) if got.size else 0.0)


def run(kind, scs, make, n_aircraft):
    """Fly the batch and the loop with the same actions. Give the largest differences and counts."""
    pool = batch_env.make_pool(scs, n_aircraft=n_aircraft)
    template = make(scs[0])
    bind = dict(params=template.params, obs_params=template.obs_params)
    reset = jax.jit(partial(batch_env.reset, **bind))
    step = jax.jit(partial(batch_env.step, kind=kind, weights=template.weights, **bind))
    keys = jax.random.split(jax.random.key(7), N_ENV)
    loops = [Loop(k, scs, make) for k in keys]
    b, obs = reset(keys, pool)
    worst, count = {}, {"resets": 0, "terminated": 0, "truncated": 0, "agent_steps": 0}

    def names(lp):
        return lp.env.possible_agents if kind == "ma" else [lp.env.agent]

    def check_obs(lp, rows, got, want, i):
        """got: batch observation. want: wrapper observation (dict per agent in MA)."""
        for key in OBS_KEYS:
            w = (np.stack([want[names(lp)[r]][key] for r in rows]) if kind == "ma"
                 else want[key][None])
            track(worst, key, np.asarray(got[key])[i][rows], w)

    for i, lp in enumerate(loops):
        first = lp.reset()
        check_obs(lp, range(len(names(lp))), obs, first, i)
    assert np.array_equal(b.scenario_id, [lp.sid for lp in loops])

    rng = np.random.default_rng(11)
    for t in range(N_DECISIONS):
        action = rng.uniform(-1, 1, (N_ENV, n_aircraft, 2))
        before_time = np.asarray(b.state.time)
        b, tr = step(b, pool, action)
        ended = np.asarray(tr.done.episode)
        for i, lp in enumerate(loops):
            if kind == "ma":
                agents = list(lp.env.agents)
                rows = [lp.env.possible_agents.index(a) for a in agents]
                o, rew, ter, tru, info = lp.env.step({a: action[i, r] for a, r in zip(agents, rows)})
                rew, ter, tru = ([x[a] for a in agents] for x in (rew, ter, tru))
                info = [info[a] for a in agents]
                over = not lp.env.agents
            else:
                rows = [0]
                o, rew, ter, tru, info = lp.env.step(action[i, 0])
                over = ter or tru
                both = ter and tru          # the reference gives the two flags; the core does not
                rew, ter, tru, info = [rew], [ter], [tru and not both], [info]
            assert rows, f"decision {t}, episode {i}: the wrapper has no agent"
            check_obs(lp, rows, tr.final_obs, o, i)
            track(worst, "reward", np.asarray(tr.reward)[i][rows], rew)
            assert np.array_equal(np.asarray(tr.done.terminated)[i][rows], ter), (t, i)
            assert np.array_equal(np.asarray(tr.done.truncated)[i][rows], tru), (t, i)
            for name in METRIC_KEYS:
                got = np.asarray(getattr(tr.final.metrics, name))[i][rows]
                assert np.array_equal(got, [x[name] for x in info]), (t, i, name)
            assert bool(ended[i]) == bool(over), (t, i)
            count["agent_steps"] += len(rows)
            count["terminated"] += int(np.sum(ter))
            count["truncated"] += int(np.sum(tru))
            if over:
                first = lp.reset()
                count["resets"] += 1
                check_obs(lp, range(len(names(lp))), tr.obs, first, i)
                assert float(np.asarray(b.state.time)[i]) == 0.0
            else:
                for key in OBS_KEYS:       # no reset: the next observation is the last one
                    assert np.array_equal(np.asarray(tr.obs[key])[i], np.asarray(tr.final_obs[key])[i])
                assert float(np.asarray(b.state.time)[i]) == before_time[i] + 10.0
        assert np.array_equal(b.scenario_id, [lp.sid for lp in loops]), t
    return worst, count


# Largest difference between the batch and the loop of single wrappers.
# Measured on 2026-12-03 (jax 0.12.1, CPU, float64), before ``decision_ma`` got one observation
# per decision. Agents, flags, counters and scenario numbers: equal. Reward: 0. Observation,
# not the same bits (two compiled programs):
# MA: waypoint_distance 2.2e-16, sector_point_distance 4.4e-16, the other keys 0.
# SA: vx_r 2.2e-15, vy_r 2.2e-15, cos_track 3.4e-15, sin_track 2.0e-15, the other keys 0.
# Limit: about 10 times the largest value, approved by the user 2026-12-03.
MA_LIMIT = SA_LIMIT = 5e-14


def test_ma_batch_is_loop_of_wrappers(golden):
    scs = scenarios(golden, MA_NAMES)
    make = share_jit(lambda sc: CompetitionZooEnv(scenario=sc, episode_time_limit=TIME_LIMIT))
    worst, count = run("ma", scs, make, n_aircraft=10)
    print("MA", worst, count)
    assert set(worst) == set(OBS_KEYS) | {"reward"}
    over = {k: v for k, v in worst.items() if v > at_least(MA_LIMIT)}
    assert not over, over
    assert count["resets"] >= 10 and count["terminated"] >= 10 and count["truncated"] >= 10, count


def test_sa_batch_is_loop_of_wrappers(golden):
    scs = scenarios(golden, SA_NAMES)
    make = share_jit(lambda sc: CompetitionEnv(scenario=sc, episode_time_limit=TIME_LIMIT))
    worst, count = run("sa", scs, make, n_aircraft=11)
    print("SA", worst, count)
    assert set(worst) == set(OBS_KEYS) | {"reward"}
    over = {k: v for k, v in worst.items() if v > at_least(SA_LIMIT)}
    assert not over, over
    assert count["resets"] >= 10 and count["terminated"] >= 2 and count["truncated"] >= 8, count


def test_padding_and_errors(golden):
    scs = scenarios(golden, MA_NAMES)
    pool = batch_env.make_pool(scs, n_aircraft=12)
    assert pool.scenario.ac_mask.shape == (4, 12) and pool.static.obstacle_lat.shape == (4, 5)
    b, obs = batch_env.reset(jax.random.split(jax.random.key(0), 3), pool)
    assert obs["x_r"].shape == (3, 12, 11) and obs["sector_point_distance"].shape == (3, 12, 12)
    # an aircraft sees the 9 other real aircraft; the 2 last slots are empty
    real = np.asarray(obs["intruder_distance"])[:, :10]
    assert np.all(real[:, :, :9] > 0) and not real[:, :, 9:].any()
    with pytest.raises(ValueError, match="no scenario"):
        batch_env.make_pool([])
    with pytest.raises(ValueError, match="areas"):
        batch_env.make_pool(scs, n_obstacles=2)
    with pytest.raises(ValueError, match="'ma' or 'sa'"):
        batch_env.step(b, pool, np.zeros((3, 12, 2)), kind="x")


# ``decision_ma`` (one observation per decision) against ``decision_ma_each_second``.
# Measured on 2026-12-03 (jax 0.12.1, CPU, float64, ``jit``, 3 recorded episodes and the short
# scenario, 538 decisions, 40 captures): state, flags and reward equal; observation: sin_drift
# 7.7e-15, cos_drift 2.1e-15, sector_point_distance 1.3e-15, the other keys below 1.2e-15.
# Limit: about 10 times the largest value, approved by the user 2026-12-03.
FAST_LIMIT = 1e-13


def test_decision_ma_is_each_second_version(golden):
    from hijax_bluesky import env, scenario_np
    from hijax_bluesky.extras import decisions
    from hijax_bluesky.extras.base_reward import RewardWeights
    from hijax_bluesky.extras.observations import ObsParams, static_np
    from hijax_bluesky.types import EnvParams
    from tree_checks import differences, merge

    worst, captures, decisions_done = {}, 0, 0
    for name, short, limit in [("ma_n10_seed1_noisy_goal.npz", False, 3000.0),
                               ("ma_n10_seed0_random.npz", True, 80.0)]:
        d = golden(name)
        d = {k: d[k] for k in d.files}
        sc = short_scenario(scenario_of(d)) if short else scenario_of(d)
        params = EnvParams(time_limit=limit)
        arrays = scenario_np.to_arrays(sc, n_aircraft=10, n_areas=5, n_area_vertices=16)
        static = static_np(sc)
        bind = dict(params=params, obs_params=ObsParams(), weights=RewardWeights())
        fast = jax.jit(partial(decisions.decision_ma, **bind))
        slow = jax.jit(partial(decisions.decision_ma_each_second, **bind))
        state = env.reset(arrays, params)
        rng = np.random.default_rng(0)
        for t in range(len(d["actions"])):
            action = rng.uniform(-1, 1, (10, 2)) if short else np.nan_to_num(np.array(d["actions"][t]))
            was = np.asarray(state.alive)
            f, s = fast(state, arrays, static, action), slow(state, arrays, static, action)
            assert not differences((f[0], f[2], f[3]), (s[0], s[2], s[3])), t
            merge(worst, differences(f[1], s[1], select=lambda x: x[was]))
            captures += int(np.sum(np.asarray(f[3].terminated)))
            decisions_done += 1
            state = f[0]
            if bool(f[3].episode):
                break
    print("fast against each second", worst, captures, decisions_done)
    assert captures >= 12 and decisions_done >= 100, (captures, decisions_done)
    over = {k: v for k, v in worst.items() if v > at_least(FAST_LIMIT)}
    assert not over, over


def test_reset_keys_do_not_repeat():
    """Five resets in a row: the keys are ``split(key, n)``, and no key comes back."""
    data = lambda k: np.asarray(jax.random.key_data(k)).reshape(-1, 2)
    key = jax.random.key(7)
    seen = [data(key)]
    for _ in range(5):
        keys, after = batch_env.reset_keys(key, N_ENV)
        assert np.array_equal(data(keys), data(jax.random.split(key, N_ENV)))
        seen += [data(keys), data(after)]
        key = after
    seen = np.concatenate(seen)
    assert len(seen) == 1 + 5 * (N_ENV + 1)
    assert len(np.unique(seen, axis=0)) == len(seen), "a key is used two times"
