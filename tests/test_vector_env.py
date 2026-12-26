"""Tests of the Gymnasium vector environment (``extras/vector_env.py``), single agent.

The reference is a Python loop over single wrappers (``CompetitionEnv``), with
a new wrapper at each reset, as in ``test_batch_env.py``. The pool has three
recorded scenarios and one short scenario; the time limit is 80 s.

Measured on 2026-12-03 (jax 0.12.1, CPU, float64): see the note at ``LIMIT``.
"""

import jax
import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("shapely")

from gymnasium.vector import AutoresetMode  # noqa: E402

from backend import at_least  # noqa: E402
from hijax_bluesky.extras.gymnasium_env import CompetitionEnv  # noqa: E402
from hijax_bluesky.extras.observations import OBS_KEYS  # noqa: E402
from hijax_bluesky.extras.vector_env import CompetitionVectorEnv  # noqa: E402
from hijax_bluesky.extras.zoo import METRIC_KEYS  # noqa: E402
from test_batch_env import SA_NAMES, TIME_LIMIT, Loop, scenarios, share_jit, track  # noqa: E402

N_ENV = 6
N_DECISIONS = 24
SEED = 7
INFO_KEYS = ("total_reward",) + METRIC_KEYS

# Largest difference between the vector environment and the loop of single wrappers.
# Measured on 2026-12-03 (CPU, float64): flags, counters and scenario numbers equal; reward and
# total_reward 0; observation: vx_r 2.2e-15, vy_r 2.2e-15, cos_track 3.4e-15, sin_track 2.0e-15,
# the other keys 0. These are the values of ``test_batch_env.py`` (same flights). The limit is
# ``SA_LIMIT`` of that test (5e-14, approved by the user 2026-12-03).
LIMIT = 5e-14


def test_vector_is_loop_of_wrappers(golden):
    scs = scenarios(golden, SA_NAMES)
    make = share_jit(lambda sc: CompetitionEnv(scenario=sc, episode_time_limit=TIME_LIMIT))
    venv = CompetitionVectorEnv(N_ENV, scenarios=scs, episode_time_limit=TIME_LIMIT)
    loops = [Loop(k, scs, make) for k in jax.random.split(jax.random.key(SEED), N_ENV)]
    worst = {}
    count = {"resets": 0, "terminated": 0, "truncated": 0}

    def check_obs(got, want, i):
        for key in OBS_KEYS:
            track(worst, key, got[key][i], want[key])

    obs, info = venv.reset(seed=SEED)
    assert venv.observation_space.contains(obs)
    assert list(obs) == list(OBS_KEYS) and list(info) == list(INFO_KEYS)
    for i, lp in enumerate(loops):
        check_obs(obs, lp.reset(), i)
        for name in INFO_KEYS:
            assert info[name][i] == lp.env.metrics[lp.env.agent][name], name
    assert np.array_equal(venv.scenario_id, [lp.sid for lp in loops])

    rng = np.random.default_rng(11)
    for t in range(N_DECISIONS):
        actions = rng.uniform(-1, 1, (N_ENV, 2))
        obs, reward, terminated, truncated, info = venv.step(actions)
        assert reward.shape == terminated.shape == truncated.shape == (N_ENV,)
        assert reward.dtype == np.float64 and terminated.dtype == truncated.dtype == bool
        assert venv.observation_space.contains(obs)
        ended = terminated | truncated
        assert ("final_obs" in info) == bool(ended.any())
        for i, lp in enumerate(loops):
            o, r, ter, tru, inf = lp.env.step(actions[i])
            track(worst, "reward", reward[i], r)
            assert (bool(terminated[i]), bool(truncated[i])) == (ter, tru), (t, i)
            if ter or tru:
                assert info["_final_obs"][i] and info["_final_info"][i]
                check_obs({k: v[None] for k, v in info["final_obs"][i].items()}, o, 0)
                for name in INFO_KEYS:
                    assert info["final_info"]["_" + name][i]
                    if name == "total_reward":
                        track(worst, name, info["final_info"][name][i], inf[name])
                    else:
                        assert info["final_info"][name][i] == inf[name], (t, i, name)
                o = lp.reset()
                inf = lp.env.metrics[lp.env.agent]
                count["resets"] += 1
                count["terminated"] += int(ter)
                count["truncated"] += int(tru)
            elif "final_obs" in info:
                assert info["final_obs"][i] is None and not info["_final_obs"][i]
            check_obs(obs, o, i)
            for name in INFO_KEYS:
                if name == "total_reward":
                    track(worst, name, info[name][i], inf[name])
                else:
                    assert info[name][i] == inf[name], (t, i, name)
        assert np.array_equal(venv.scenario_id, [lp.sid for lp in loops]), t
    print("vector", worst, count)
    assert set(worst) == set(OBS_KEYS) | {"reward", "total_reward"}
    over = {k: v for k, v in worst.items() if v > at_least(LIMIT)}
    assert not over, over
    assert count["resets"] >= 10 and count["terminated"] >= 2 and count["truncated"] >= 8, count


def test_spaces_seed_and_errors(golden):
    scs = scenarios(golden, SA_NAMES)
    venv = CompetitionVectorEnv(4, scenarios=scs)
    single = CompetitionEnv()
    assert venv.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
    assert venv.num_envs == 4
    assert venv.single_action_space == single.action_space
    assert venv.single_observation_space == single.observation_space
    assert venv.action_space.shape == (4, 2)
    with pytest.raises(RuntimeError, match="reset"):
        venv.step(np.zeros((4, 2)))
    with pytest.raises(RuntimeError, match="reset"):
        venv.scenario_id
    obs, _ = venv.reset(seed=3)
    first = np.asarray(jax.random.key_data(jax.random.split(jax.random.key(3), 4)))
    assert not (first == np.asarray(jax.random.key_data(venv._key))).all(axis=-1).any(), \
        "the key for the next reset is a key of this reset"
    assert all(obs[k].shape == (4,) + single.observation_space[k].shape for k in OBS_KEYS)
    ids = venv.scenario_id
    again, _ = venv.reset(seed=3)
    assert np.array_equal(ids, venv.scenario_id)
    assert all(np.array_equal(obs[k], again[k]) for k in OBS_KEYS), "the same seed gives another reset"
    seen = {tuple(venv.scenario_id)}
    for _ in range(5):                       # no seed: the random sequence continues
        venv.reset()
        seen.add(tuple(venv.scenario_id))
    assert len(seen) > 1
    with pytest.raises(ValueError, match="1 or more"):
        CompetitionVectorEnv(0, scenarios=scs)
    with pytest.raises(ValueError, match="one agent"):
        CompetitionVectorEnv(2, scenarios=[scs[0].__class__(center=scs[0].center, sector=scs[0].sector)])
    with pytest.raises(ValueError, match="intruders"):
        CompetitionVectorEnv(2, scenarios=scs, n_intruders=3)


def test_generated_pool():
    venv = CompetitionVectorEnv(3, n_scenarios=4, pool_seed=1)
    obs, info = venv.reset(seed=0)
    assert len(venv.scenarios) == 4 and venv.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = venv.step(venv.action_space.sample())
    assert np.isfinite(reward).all() and np.all(info["flight_time"] == 10.0)
