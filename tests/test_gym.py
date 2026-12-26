"""Test 6 for SA: the Gymnasium wrapper (``extras/gymnasium_env.py``).

- API: the Gymnasium checker ``check_env``.
- Spaces: the keys, shapes, limits and types of the reference environment
  (``CompetitionEnv`` and ``core/observations.py``, commit eea6d71), typed from
  that source (``test_zoo.expected_space`` with ``n_intruders + 1`` aircraft).
- Flight: ``reset(seed)`` gives the scenario of the golden episode with that
  seed. The replay of the recorded actions through the wrapper gives the
  recorded rewards, end flags and counters.
- Observation values: compared with the BlueSky observations in
  ``tests/golden/obs_sa_*.npz`` (``scripts/record_golden.py --kinds sa_obs``):
  the reset, each 5th decision and the last decision. Skipped without the files.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("shapely")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from hijax_bluesky.extras.gymnasium_env import CompetitionEnv  # noqa: E402
from replay import METRIC_FIELDS, scenario_of  # noqa: E402
from test_zoo import INFO_KEYS, OBS_LIMIT, expected_space, load  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
SA_FILES = sorted(p.name for p in GOLDEN.glob("sa_*.npz"))
OBS_FILES = sorted(p.name for p in GOLDEN.glob("obs_sa_*.npz"))


def test_gymnasium_api():
    check_env(CompetitionEnv(), skip_render_check=True)


@pytest.mark.parametrize("n_intruders, n_obstacles", [(10, 5), (3, 2)])
def test_spaces_and_first_observation(n_intruders, n_obstacles):
    env = CompetitionEnv(n_intruders=n_intruders, n_obstacles=n_obstacles)
    want = expected_space(n_intruders + 1, n_obstacles)
    obs, info = env.reset(seed=4)
    space = env.observation_space
    assert list(space.spaces) == sorted(want)        # a gymnasium Dict space sorts its keys
    for key, (slots, low, high) in want.items():
        box = space[key]
        assert box.shape == (slots,) and box.dtype == np.float64
        assert np.all(box.low == low) and np.all(box.high == high)
        assert obs[key].shape == (slots,) and obs[key].dtype == np.float64
    assert list(obs) == list(want) and space.contains(obs)
    assert env.action_space.shape == (2,) and env.action_space.dtype == np.float64
    assert list(info) == INFO_KEYS and env.agent == "KL001"
    # all intruders exist at the reset: no empty slot
    assert np.all(obs["intruder_distance"] > 0)


def replay_wrapper(d, on_step=None):
    """Replay a golden SA episode through the wrapper. Give the largest differences."""
    env = CompetitionEnv()
    obs, info = env.reset(seed=int(json.loads(str(d["meta"]))["seed"]))
    want = scenario_of(d)
    assert env.scenario.sector == want.sector and env.scenario.center == want.center
    assert [o.vertices for o in env.scenario.obstacles] == [o.vertices for o in want.obstacles]
    assert [(a.ac_id, a.start, a.goal, a.heading, a.speed) for a in env.scenario.agents] == [
        (a.ac_id, a.start, a.goal, a.heading, a.speed) for a in want.agents]
    assert [(r.ac_id, [tuple(p) for p in r.waypoints], r.speed)
            for r in env.scenario.intruder_routes] == [
        (r.ac_id, r.waypoints, r.speed) for r in want.intruder_routes]
    assert [info[key] for key in METRIC_FIELDS] == list(d["metrics"][0, 0, 1:])
    if on_step:
        on_step(-1, obs)
    worst = {"reward": 0.0, "total_reward": 0.0}
    for t in range(d["actions"].shape[0]):
        obs, rew, ter, tru, info = env.step(d["actions"][t])
        k1 = int(d["decision_end_second"][t])
        assert ter == (d["terminated"][t] == 1) and tru == (d["truncated"][t] == 1)
        worst["reward"] = max(worst["reward"], abs(rew - d["rewards"][t]))
        worst["total_reward"] = max(worst["total_reward"],
                                    abs(info["total_reward"] - d["metrics"][k1, 0, 0]))
        assert [info[key] for key in METRIC_FIELDS] == list(d["metrics"][k1, 0, 1:]), (
            f"decision {t}: counters")
        if on_step:
            on_step(t, obs)
    assert ter or tru
    return worst


@pytest.mark.parametrize("name", ["sa_seed0_noisy_goal.npz", "sa_seed1_random.npz",
                                  "sa_seed2_straight.npz"])
def test_wrapper_replays_bluesky_episode(golden, name):
    worst = replay_wrapper(load(golden, name))
    assert worst["reward"] <= 1e-13 and worst["total_reward"] <= 5e-12, worst


def test_fixed_scenario_and_errors(golden):
    d = load(golden, "sa_seed0_straight.npz")
    env = CompetitionEnv(scenario=scenario_of(d))
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(2))
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    with pytest.raises(ValueError, match="no rendering"):
        CompetitionEnv(render_mode="human")
    with pytest.raises(ValueError, match="intruders"):
        CompetitionEnv(scenario=scenario_of(d), n_intruders=4)
    with pytest.raises(ValueError, match="one agent"):
        CompetitionEnv(scenario=scenario_of(load(golden, "ma_n10_seed0_straight.npz")))
    with pytest.raises(ValueError, match="areas"):
        CompetitionEnv(scenario=scenario_of(d), n_obstacles=2).reset()


def obs_differences(golden, name):
    """Give ``{key: largest difference}`` to the BlueSky observations, and the number of records."""
    o = load(golden, name)
    d = load(golden, name[len("obs_"):])
    assert np.array_equal(o["actions"], d["actions"]), "not the same episode"
    record = {int(t): r for r, t in enumerate(o["obs_decision"])}
    worst = {str(k): 0.0 for k in o["obs_keys"]}
    seen = []

    def on_step(t, obs):
        if t not in record:
            return
        seen.append(t)
        for key in worst:
            want = o[f"obs_{key}"][record[t]][0]
            assert obs[key].shape == want.shape, key
            worst[key] = max(worst[key], float(np.abs(obs[key] - want).max()))

    replay_wrapper(d, on_step)
    assert len(seen) == len(record)
    return worst, len(seen)


# Measured on 2026-12-02 (jax 0.12.1, CPU, float64, wrapper with ``jit``, 9 episodes, 309 records):
# inside_sector 0, obstacle_radius 2.2e-16, waypoint_distance 2.4e-14, obstacle_distance 3.6e-14,
# sector_point_distance 4.2e-14, sector_point_sin_bearing 7.6e-14, sector_point_cos_bearing 9.7e-14,
# airspeed 1.1e-13, sin_drift 1.2e-13, cos_drift 1.3e-13, obstacle_sin_bearing 5.1e-13,
# obstacle_cos_bearing 5.7e-13, intruder_distance 2.9e-12, y_r 3.9e-12, x_r 4.1e-12,
# cos_track 1.3e-11, vx_r 1.6e-11, vy_r 1.6e-11, sin_track 1.7e-11.
# Limits: those of the MA observation, except five intruder keys. These are about 10 times the
# SA value: an intruder on a route differs more from BlueSky than an agent (heading 1.0e-9 deg,
# position 4.8e-11 deg, see ``test_episode_sa.py``), and the observation shows that difference.
SA_OBS_LIMIT = dict(OBS_LIMIT, intruder_distance=3e-11, x_r=4e-11, y_r=4e-11, vx_r=2e-10,
                    vy_r=2e-10, cos_track=2e-10, sin_track=2e-10)


@pytest.mark.skipif(not OBS_FILES, reason="no tests/golden/obs_sa_*.npz; record them with "
                    "scripts/record_golden.py --kinds sa_obs")
@pytest.mark.parametrize("name", OBS_FILES or ["none"])
def test_observation_values_against_bluesky(golden, name):
    worst, n_records = obs_differences(golden, name)
    assert n_records >= 10 and set(worst) == set(SA_OBS_LIMIT)
    over = {k: f"{v:.3e} (limit {SA_OBS_LIMIT[k]:.1e})" for k, v in worst.items()
            if v > SA_OBS_LIMIT[k]}
    assert not over, f"largest differences above the limit: {over}"


def test_nine_observation_files():
    assert len(OBS_FILES) == 9, "tests/golden/obs_sa_*.npz are part of the repo"
