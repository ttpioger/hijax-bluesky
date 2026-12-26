"""Test 6 for MA: the PettingZoo wrapper (``extras/zoo.py``) and the observation port.

- API: the PettingZoo checker ``parallel_api_test``.
- Spaces: the keys, shapes, limits and types of the reference environment
  (``CompetitionZooEnv`` and ``core/observations.py``, commit eea6d71). The
  expected values below were typed from that source. BlueSky is not installed
  here, so the two space objects are not compared directly.
- Flight: ``reset(seed)`` gives the scenario of the golden episode with that
  seed. The replay of the recorded actions through the wrapper gives the
  recorded rewards, end flags and counters. Limits: those of test 3 (``jit``).
- Observation values: compared with the BlueSky observations in
  ``tests/golden/obs_ma_*.npz`` (``scripts/record_golden.py --kinds ma_obs``):
  the reset, each 5th decision and each decision in which an agent ends.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("shapely")

from pettingzoo.test import parallel_api_test  # noqa: E402

from hijax_bluesky.extras.zoo import CompetitionZooEnv  # noqa: E402
from replay import METRIC_FIELDS, scenario_of  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
OBS_FILES = sorted(p.name for p in GOLDEN.glob("obs_ma_*.npz"))

# key -> (slots, low, high) of the reference environment with n agents and k obstacle slots
def expected_space(n, k):
    inf = np.inf
    return {
        "cos_drift": (1, -1.0, 1.0), "sin_drift": (1, -1.0, 1.0), "waypoint_distance": (1, -inf, inf),
        "airspeed": (1, -inf, inf),
        "x_r": (n - 1, -inf, inf), "y_r": (n - 1, -inf, inf), "vx_r": (n - 1, -inf, inf),
        "vy_r": (n - 1, -inf, inf), "cos_track": (n - 1, -1.0, 1.0), "sin_track": (n - 1, -1.0, 1.0),
        "intruder_distance": (n - 1, -inf, inf),
        "obstacle_distance": (k, -inf, inf), "obstacle_cos_bearing": (k, -1.0, 1.0),
        "obstacle_sin_bearing": (k, -1.0, 1.0), "obstacle_radius": (k, 0.0, inf),
        "sector_point_distance": (12, -inf, inf), "sector_point_cos_bearing": (12, -1.0, 1.0),
        "sector_point_sin_bearing": (12, -1.0, 1.0), "inside_sector": (1, 0.0, 1.0),
    }


INFO_KEYS = ["total_reward"] + METRIC_FIELDS


def load(golden, name):
    d = golden(name)
    return {k: d[k] for k in d.files}


@pytest.mark.parametrize("n_agents", [2, 10])
def test_pettingzoo_api(n_agents):
    parallel_api_test(CompetitionZooEnv(n_agents=n_agents), num_cycles=350)


@pytest.mark.parametrize("n_agents, n_obstacles", [(10, 5), (20, 5), (3, 2)])
def test_spaces_and_first_observation(n_agents, n_obstacles):
    env = CompetitionZooEnv(n_agents=n_agents, n_obstacles=n_obstacles)
    want = expected_space(n_agents, n_obstacles)
    assert env.possible_agents == [f"KL00{i + 1}" for i in range(n_agents)]
    obs, infos = env.reset(seed=4)
    assert list(obs) == env.possible_agents == env.agents
    for agent in env.possible_agents:
        space = env.observation_space(agent)
        assert list(space.spaces) == sorted(want)    # a gymnasium Dict space sorts its keys
        for key, (slots, low, high) in want.items():
            box = space[key]
            assert box.shape == (slots,) and box.dtype == np.float64
            assert np.all(box.low == low) and np.all(box.high == high)
            assert obs[agent][key].shape == (slots,) and obs[agent][key].dtype == np.float64
        assert list(obs[agent]) == list(want)
        assert space.contains(obs[agent])
        act = env.action_space(agent)
        assert act.shape == (2,) and act.dtype == np.float64
        assert np.all(act.low == -1.0) and np.all(act.high == 1.0)
        assert list(infos[agent]) == INFO_KEYS


def replay_wrapper(d, on_step=None):
    """Replay a golden episode through the wrapper. Give the largest differences."""
    n = d["lat"].shape[1]
    env = CompetitionZooEnv(n_agents=n)
    obs, infos = env.reset(seed=int(json.loads(str(d["meta"]))["seed"]))
    want = scenario_of(d)
    assert env.scenario.sector == want.sector and env.scenario.center == want.center
    assert [o.vertices for o in env.scenario.obstacles] == [o.vertices for o in want.obstacles]
    assert [(a.ac_id, a.start, a.goal, a.heading, a.speed) for a in env.scenario.agents] == [
        (a.ac_id, a.start, a.goal, a.heading, a.speed) for a in want.agents]
    ids = [str(i) for i in d["ids"]]
    assert env.possible_agents == ids
    if on_step:
        on_step(-1, obs)
    worst = {"reward": 0.0, "total_reward": 0.0}
    for t in range(d["actions"].shape[0]):
        present = [a for i, a in enumerate(ids) if d["terminated"][t, i] >= 0]
        assert env.agents == present, f"decision {t}: other agents than BlueSky"
        obs, rew, ter, tru, infos = env.step({a: d["actions"][t, ids.index(a)] for a in present})
        assert list(obs) == list(rew) == list(ter) == list(tru) == list(infos) == present
        k1 = int(d["decision_end_second"][t])
        for a in present:
            i = ids.index(a)
            assert ter[a] == (d["terminated"][t, i] == 1) and tru[a] == (d["truncated"][t, i] == 1)
            worst["reward"] = max(worst["reward"], abs(rew[a] - d["rewards"][t, i]))
            worst["total_reward"] = max(worst["total_reward"],
                                        abs(infos[a]["total_reward"] - d["metrics"][k1, i, 0]))
            got = [infos[a][key] for key in METRIC_FIELDS]
            assert got == list(d["metrics"][k1, i, 1:]), f"decision {t}, {a}: counters"
        assert env.sim_time == k1
        if on_step:
            on_step(t, obs)
    assert env.agents == []
    return worst


@pytest.mark.parametrize("name", ["ma_n10_seed0_noisy_goal.npz", "ma_n10_seed1_random.npz",
                                  "ma_n20_seed0_noisy_goal.npz"])
def test_wrapper_replays_bluesky_episode(golden, name):
    worst = replay_wrapper(load(golden, name))
    assert worst["reward"] <= 1e-13 and worst["total_reward"] <= 5e-12, worst


def test_fixed_scenario_and_errors(golden):
    d = load(golden, "ma_n10_seed0_straight.npz")
    env = CompetitionZooEnv(scenario=scenario_of(d))
    assert env.possible_agents == [str(i) for i in d["ids"]]
    with pytest.raises(RuntimeError, match="reset"):
        env.step({})
    obs, _ = env.reset()
    assert env.observation_space(env.agents[0]).contains(obs[env.agents[0]])
    with pytest.raises(ValueError, match="2 or more"):
        CompetitionZooEnv(n_agents=1)
    with pytest.raises(ValueError, match="no rendering"):
        CompetitionZooEnv(render_mode="human")
    with pytest.raises(ValueError, match="areas"):
        CompetitionZooEnv(scenario=scenario_of(d), n_obstacles=2).reset()


def obs_differences(golden, name):
    """Give ``{key: largest difference}`` to the BlueSky observations, and the number of records."""
    o = load(golden, name)
    d = load(golden, name[len("obs_"):])
    assert np.array_equal(o["actions"], d["actions"], equal_nan=True), "not the same episode"
    ids = [str(i) for i in d["ids"]]
    record = {int(t): r for r, t in enumerate(o["obs_decision"])}
    worst = {str(k): 0.0 for k in o["obs_keys"]}
    seen = []

    def on_step(t, obs):
        if t not in record:
            return
        seen.append(t)
        for key in worst:
            want = o[f"obs_{key}"][record[t]]
            present = ~np.isnan(want).all(axis=1)
            assert [ids[i] for i in np.flatnonzero(present)] == list(obs), f"decision {t}: agents"
            got = np.stack([obs[a][key] for a in obs])
            assert got.shape == want[present].shape, key
            worst[key] = max(worst[key], float(np.abs(got - want[present]).max()))

    replay_wrapper(d, on_step)
    assert len(seen) == len(record)
    return worst, len(seen)


# Limits: about 10 times the largest difference measured on 2026-12-02 (jax 0.12.1, CPU,
# float64, wrapper with ``jit``, 12 episodes). Measured: inside_sector 0, obstacle_radius 2.2e-16,
# intruder_distance 7.1e-14, x_r 8.1e-14, y_r 8.5e-14, waypoint_distance 1.6e-13,
# obstacle_distance 1.8e-13, sector_point_distance 1.9e-13, vx_r 3.1e-13, vy_r 3.0e-13,
# airspeed 4.8e-13, sin_drift 5.2e-13, cos_drift 5.9e-13, obstacle_sin_bearing 2.5e-13,
# obstacle_cos_bearing 5.7e-13, cos_track 3.2e-12, sin_track 3.9e-12,
# sector_point_cos_bearing 4.0e-12, sector_point_sin_bearing 4.7e-12.
OBS_LIMIT = {
    "inside_sector": 0.0, "obstacle_radius": 2.5e-15,
    "intruder_distance": 1e-12, "x_r": 1e-12, "y_r": 1e-12,
    "waypoint_distance": 2e-12, "obstacle_distance": 2e-12, "sector_point_distance": 2e-12,
    "vx_r": 3e-12, "vy_r": 3e-12, "airspeed": 5e-12,
    "sin_drift": 6e-12, "cos_drift": 6e-12,
    "obstacle_sin_bearing": 6e-12, "obstacle_cos_bearing": 6e-12,
    "cos_track": 5e-11, "sin_track": 5e-11,
    "sector_point_cos_bearing": 5e-11, "sector_point_sin_bearing": 5e-11,
}


@pytest.mark.skipif(not OBS_FILES, reason="no tests/golden/obs_ma_*.npz; record them with "
                    "scripts/record_golden.py --kinds ma_obs")
@pytest.mark.parametrize("name", OBS_FILES or ["none"])
def test_observation_values_against_bluesky(golden, name):
    worst, n_records = obs_differences(golden, name)
    assert n_records >= 10 and set(worst) == set(OBS_LIMIT)
    over = {k: f"{v:.3e} (limit {OBS_LIMIT[k]:.1e})" for k, v in worst.items() if v > OBS_LIMIT[k]}
    assert not over, f"largest differences above the limit: {over}"


def test_twelve_observation_files():
    assert len(OBS_FILES) == 12, "tests/golden/obs_ma_*.npz are part of the repo"
