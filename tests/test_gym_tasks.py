"""The BlueSky Gym tasks of group A against recorded BlueSky episodes (plan step P3).

Tasks: plan_waypoint, static_obstacle, sector_cr (single agent), sector_cr (multi
agent, PettingZoo) and horizontal_cr. Records: ``tests/golden/gym_*.npz``
(``scripts/record_golden_gym.py``), 36 episodes with one state per simulator update.

- Scenario: the generator with the seed of the record gives the recorded scenario, same bits.
  Where NumPy uses AVX-512 the limit is ``backend.SCENARIO_LIMIT_AVX512`` (see ``backend.py``).
- Flight in plain JAX: the state and the performance values of each update have the same bits
  as BlueSky, in these 36 episodes. In the default run: one episode per task, the first
  ``EAGER_UPDATES`` updates. All updates of all episodes: marked ``slow``.
  This is not true for each episode. The sine and the cosine of JAX (CPU) and of NumPy differ by
  1 ulp (unit in the last place) in about 0.15 % of the arguments (1,451 and 1,374 of 1,000,000
  values, laptop). The position update rounds most of these differences away. In 2 of 248 new
  episodes of a check on DAIC (horizontal_cr seed 33) the longitude of one aircraft differs by
  1 ulp (8.9e-16 deg) from update 265 on (2026-12-26).
- Flight and decisions with ``jit``: equal end flags, equal integer values, and float values
  inside the limits below.
- The Gymnasium and PettingZoo wrappers give the recorded episode, with the keys of the reference.

Limits: about 10 times the largest value measured on the laptop CPU, rounded up to one digit
(``scripts/measure_gym_tasks.py``). The values of all 36 episodes are in
``results/gym_tasks_laptop_cpu_2026-12-27_p3d.json``. The rule is applied to each key again when
an episode is added (15 limits of sector_cr were not, and a check on DAIC found it).
The user approved the limits on 2026-12-27.

The track of an intruder (``cos_track``, ``sin_track``) has no fixed limit. It is the angle of the
relative velocity, so its round-off grows as 1 / relative speed (1.1e-11 at 0.27 m/s in the
episode ``sector_cr_seed0_turn``; the reference formula has the same property). The tests check
``obs_track_times_speed``: the track difference times the recorded relative speed, in m/s
(``gym_replay.track_times_speed``; an independent check on DAIC recommended it, 2026-12-26).
The track is not checked where the recorded relative speed is exactly 0.

The values that take the drift to a waypoint have no fixed limit either (``NO_LIMIT``): the
drift is ``heading - bearing``, and the round-off of the bearing grows as 1 / distance to the
waypoint. The tests check the difference times the recorded distance, in m
(``gym_replay.DriftSums``: ``obs_drift_times_distance``, ``reward_times_distance``,
``total_reward_times_distance``, ``average_drift_times_distance``; user decision 2026-12-27).
On a GPU a float difference below ``backend.GPU_LIMIT`` passes (``backend.at_least``). End flags,
counts and the scenario of the generator (NumPy) stay exact. Not run on a GPU yet.
"""
import jax
import numpy as np
import pytest

import gym_cases
import gym_replay
import backend
from backend import at_least
from hijax_bluesky.tasks import gen, sector_cr

FILES = gym_cases.FILES
FAST = [f"{env}_seed0_random" for env in gym_cases.ENVS]      # plain JAX flight in the default run
EAGER_UPDATES = 300

# Largest permitted difference to BlueSky with ``jit``, per value. A key that is not here must be 0.
# Approved by the user on 2026-12-27.
FLIGHT_LIMIT = {
    "plan_waypoint": {"lat": 8e-13, "lon": 2e-13, "hdg": 5e-12, "ap_trk": 5e-12, "tgt_hdg": 5e-12,
                      "drag": 8e-11, "max_thrust": 3e-10, "thrust": 2e-10, "fuelflow": 2e-15},
    "static_obstacle": {"reset_hdg": 2e-13, "reset_ap_trk": 2e-13, "lat": 8e-14, "lon": 3e-13,
                        "hdg": 3e-11, "tas": 4e-11, "cas": 4e-11, "ax": 4e-13, "selspd": 4e-11,
                        "ap_trk": 3e-11, "distflown": 3e-09, "ap_tas": 4e-11, "tgt_hdg": 3e-11,
                        "tgt_tas": 4e-11, "drag": 2e-08, "max_thrust": 2e-08, "thrust": 3e-08,
                        "fuelflow": 3e-13, "axmax": 4e-13},
    "sector_cr": {"lat": 8e-14, "lon": 7e-14, "hdg": 4e-11, "tas": 4e-11, "cas": 4e-11, "ax": 4e-13,
                  "selspd": 4e-11, "ap_trk": 4e-11, "distflown": 3e-09, "ap_tas": 4e-11,
                  "tgt_hdg": 4e-11, "tgt_tas": 4e-11, "drag": 2e-08, "max_thrust": 2e-08,
                  "thrust": 3e-08, "fuelflow": 3e-13, "axmax": 4e-13},
    "sector_cr_ma": {"lat": 8e-14, "lon": 8e-14, "hdg": 2e-11, "tas": 7e-11, "cas": 7e-11, "ax": 6e-13,
                     "selspd": 6e-11, "ap_trk": 2e-11, "distflown": 8e-09, "ap_tas": 6e-11,
                     "tgt_hdg": 2e-11, "tgt_tas": 7e-11, "drag": 2e-08, "max_thrust": 3e-08,
                     "thrust": 5e-08, "fuelflow": 5e-13, "axmax": 6e-13},
    "horizontal_cr": {"lat": 8e-13, "lon": 9e-14, "hdg": 3e-12, "ap_trk": 3e-12, "distflown": 3e-12,
                      "tgt_hdg": 3e-12, "drag": 8e-11, "max_thrust": 3e-10, "thrust": 2e-10,
                      "fuelflow": 3e-15},
}
STEP_LIMIT = {
    "plan_waypoint": {"obs_drift_times_distance": 9e-8, "obs_waypoint_distance": 2e-12,
                      "end_lat": 8e-13, "end_lon": 2e-13, "end_hdg": 5e-12, "end_ap_trk": 5e-12},
    "static_obstacle": {"obs_drift_times_distance": 3e-8, "obs_waypoint_distance": 7e-14,
                        "obs_obstacle_distance": 1e-13, "obs_obstacle_cos_bearing": 5e-13,
                        "obs_obstacle_sin_bearing": 5e-13, "obs_obstacle_radius": 2e-15,
                        "reward_times_distance": 3e-10, "total_reward_times_distance": 7e-11,
                        "average_drift_times_distance": 2e-8,
                        "end_lat": 8e-14, "end_lon": 3e-13, "end_hdg": 3e-11, "end_tas": 4e-11,
                        "end_cas": 4e-11, "end_selspd": 4e-11, "end_ap_trk": 3e-11,
                        "end_distflown": 3e-09},
    "sector_cr": {"obs_drift_times_distance": 5e-8, "obs_airspeed": 6e-12,
                  "obs_x_r": 7e-14, "obs_y_r": 8e-14, "obs_vx_r": 7e-13, "obs_vy_r": 7e-13,
                  "obs_track_times_speed": 7e-11, "obs_intruder_distance": 4e-14,
                  "reward_times_distance": 5e-9, "total_reward_times_distance": 5e-10,
                  "average_drift_times_distance": 5e-9,
                  "end_lat": 8e-14, "end_lon": 7e-14, "end_hdg": 4e-11, "end_tas": 4e-11,
                  "end_cas": 4e-11, "end_selspd": 4e-11, "end_ap_trk": 4e-11, "end_distflown": 3e-09},
    "sector_cr_ma": {"obs": 2e-11, "obs_track_times_speed": 6e-11, "obs_drift_times_distance": 2e-7,
                     "reward_times_distance": 2e-8, "total_reward_times_distance": 2e-9,
                     "average_drift_times_distance": 4e-9, "end_lat": 8e-14, "end_lon": 8e-14, "end_hdg": 2e-11,
                     "end_tas": 7e-11, "end_cas": 6e-11, "end_ax": 6e-13, "end_selspd": 6e-11,
                     "end_ap_trk": 2e-11, "end_distflown": 8e-09},
    "horizontal_cr": {"obs_x_r": 2e-13, "obs_y_r": 2e-13, "obs_vx_r": 4e-14, "obs_vy_r": 4e-14,
                      "obs_track_times_speed": 4e-12, "obs_intruder_distance": 2e-13,
                      "obs_drift_times_distance": 1e-7, "obs_waypoint_distance": 5e-13,
                      "reward_times_distance": 9e-9, "total_reward_times_distance": 1e-9,
                      "average_drift_times_distance": 7e-9,
                      "end_lat": 8e-13, "end_lon": 9e-14, "end_hdg": 3e-12, "end_ap_trk": 3e-12},
}
# ``end_<field>`` is the flight state at the end of a decision. Where the 36 episodes give 0 for it
# (no own limit above), it takes the flight limit of the field: the value is not 0 in each episode
# (static_obstacle ``end_ax``: 4.7e-14 in 4 of 30 new episodes of a check on DAIC, 2026-12-26).
for _env, _limits in STEP_LIMIT.items():
    for _field in gym_replay.STATE:
        if _field in FLIGHT_LIMIT[_env]:
            _limits.setdefault(f"end_{_field}", FLIGHT_LIMIT[_env][_field])
COUNTS = ("updates", "decisions", "ended", "terminated", "truncated")
# Reported, not limited: a weighted value checks these values (see the text at the top).
_TRACK, _DRIFT = ("obs_cos_track", "obs_sin_track"), ("obs_cos_drift", "obs_sin_drift")
_REWARD = ("reward", "total_reward", "info_average_drift")
NO_LIMIT = {
    "plan_waypoint": _DRIFT,                    # its reward takes no drift: it stays exact
    "static_obstacle": _DRIFT + _REWARD,
    "sector_cr": _DRIFT + _TRACK + _REWARD,
    "sector_cr_ma": ("obs_drift", "obs_track", "reward", "info_total_reward", "info_average_drift"),
    "horizontal_cr": _DRIFT + _TRACK + _REWARD,
}
# The weighted values that the replay of a task must give (a missing one would leave ``NO_LIMIT`` values unchecked).
_SUMS = ("reward_times_distance", "total_reward_times_distance", "average_drift_times_distance")
WEIGHTED = {
    "plan_waypoint": ("obs_drift_times_distance",),
    "static_obstacle": ("obs_drift_times_distance",) + _SUMS,
    "sector_cr": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
    "sector_cr_ma": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
    "horizontal_cr": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
}


def test_track_times_speed_is_the_difference_times_the_recorded_speed():
    rec_cos, rec_sin = np.array([1.0, 0.0, np.nan]), np.array([0.0, 1.0, np.nan])
    vx, vy = np.array([0.5, 0.0, np.nan]), np.array([0.0, 0.25, np.nan])      # 75 m/s and 37.5 m/s
    measure = gym_replay.track_times_speed
    assert measure(rec_cos, rec_sin, rec_cos, rec_sin, vx, vy) == 0.0
    assert measure(rec_cos + np.array([0.5, 0.0, 0.0]), rec_sin, rec_cos, rec_sin, vx, vy) == 37.5
    assert measure(rec_cos, rec_sin + np.array([0.0, 0.5, 0.0]), rec_cos, rec_sin, vx, vy) == 18.75
    one_side = np.array([1.0, np.nan, np.nan])                                # a NaN that the record has not
    assert measure(one_side, rec_sin, rec_cos, rec_sin, vx, vy) == float("inf")
    with pytest.raises(AssertionError):
        measure(rec_cos[:2], rec_sin, rec_cos, rec_sin, vx, vy)


def test_times_is_the_difference_times_the_weight():
    rec, weight = np.array([1.0, 2.0, np.nan]), np.array([4.0, 8.0, 16.0])
    assert gym_replay.times(rec, rec, weight) == 0.0
    assert gym_replay.times(rec + np.array([0.5, 0.25, 0.0]), rec, weight) == 2.0
    assert gym_replay.times(np.array([1.0, np.nan, np.nan]), rec, weight) == float("inf")
    with pytest.raises(AssertionError):
        gym_replay.times(rec[:2], rec, weight)


def test_drift_sums_weigh_with_the_recorded_distance():
    """Two observations per agent column, the reward of decision 0 takes the drift of observation 1."""
    sums, out = gym_replay.DriftSums(np.array([[100.0, 200.0], [50.0, 25.0]]), 1), {}
    zero = np.zeros(2)
    sums.obs(out, 0, zero + 0.5, zero, zero, zero)                   # 0.5 * 200 m
    assert out["obs_drift_times_distance"] == 100.0
    sums.obs(out, 1, zero, np.array([0.0, 8.0]), zero, zero)         # 8 * 25 m
    assert out["obs_drift_times_distance"] == 200.0
    sums.reward(out, 0, np.array([1.0, 0.0]), zero, 3.0, 0.0, 0.25, 0.0)
    assert out["reward_times_distance"] == 50.0                      # 1 * 50 m
    assert out["total_reward_times_distance"] == 3.0 / (1 / 50 + 1 / 25)
    assert out["average_drift_times_distance"] == 0.25 * 2 / (1 / 50 + 1 / 25)
    none = gym_replay.DriftSums(np.ones((2, 1)), None)               # a task with no drift in the reward
    none.reward(out2 := {}, 0, zero[:1], zero[:1], None, None, 0.0, 0.0)
    assert out2 == {}


def test_distance_to_a_waypoint_is_in_metres():
    one_degree = gym_replay.distance_m(52.0, 4.0, 53.0, 4.0)
    assert abs(one_degree - 6371000.0 * np.pi / 180) < 1e-6
    assert gym_replay.distance_m(52.0, 4.0, 52.0, 4.0) == 0.0


def test_avx512_is_read_from_numpy():
    laptop = {"arcsin": {"dd": {"current": "baseline(X86_V2)", "available": "X86_V4 baseline(X86_V2)"}},
              "sin": {"dd": {"current": "X86_V3", "available": "X86_V4 X86_V3 baseline(X86_V2)"}}}
    cor1 = {"arcsin": {"dd": {"current": "X86_V4", "available": "X86_V4 baseline(X86_V2)"}},
            "sin": {"dd": {"current": "X86_V3", "available": "X86_V4 X86_V3 baseline(X86_V2)"}}}
    assert not backend.numpy_uses_avx512(laptop) and backend.numpy_uses_avx512(cor1)
    assert backend.numpy_uses_avx512({"cos": {"dd": {"current": "AVX512_SKX", "available": ""}}})
    assert backend.scenario_limit() in (0.0, backend.SCENARIO_LIMIT_AVX512)
    assert isinstance(backend.numpy_uses_avx512(), bool)             # NumPy answers on this machine


@pytest.fixture(scope="module")
def case():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = gym_cases.Case(name)
        return cache[name]
    return get


def over(values, limits, exact=False, skip=()):
    """Give the values that are above their limit (no limit: 0).

    exact: False uses the GPU rule of ``backend.at_least``. True demands the limit on each backend.
    skip: keys with no limit (``NO_LIMIT`` of the task).
    """
    limit = (lambda k: limits.get(k, 0.0)) if exact else (lambda k: at_least(limits.get(k, 0.0)))
    return {k: v for k, v in values.items() if k not in COUNTS + tuple(skip) and v > limit(k)}


def test_the_records_are_complete():
    assert len(FILES) == 36
    assert {gym_cases.env_of(f) for f in FILES} == set(gym_cases.ENVS)


@pytest.mark.parametrize("name", FILES)
def test_generator_gives_the_scenario_of_bluesky(case, name):
    limit = backend.scenario_limit()                                          # NumPy only: no GPU rule
    assert {k: v for k, v in case(name).scenario_differences().items() if v > limit} == {}


@pytest.mark.parametrize("name", FAST)
def test_flight_in_plain_jax_has_the_bits_of_bluesky(case, name):
    out = case(name).flight(False, EAGER_UPDATES)
    assert out["updates"] >= min(EAGER_UPDATES, len(case(name).d["simt"]) - 1)
    assert over(out, {}) == {}


@pytest.mark.slow
@pytest.mark.parametrize("name", FILES)
def test_flight_in_plain_jax_has_the_bits_of_bluesky_all_updates(case, name):
    out = case(name).flight(False)
    assert out["updates"] == len(case(name).d["simt"]) - 1
    assert over(out, {}) == {}


@pytest.mark.parametrize("name", FILES)
def test_flight_with_jit_is_inside_the_limits(case, name):
    c = case(name)
    out = c.flight(True)
    assert out["updates"] == len(c.d["simt"]) - 1
    assert over(out, FLIGHT_LIMIT[c.env]) == {}


@pytest.mark.parametrize("name", FILES)
def test_decisions_with_jit_are_those_of_bluesky(case, name):
    c = case(name)
    out = c.steps()
    assert out["terminated"] == 0 and out["truncated"] == 0
    assert out["decisions"] == len(c.d["rewards"])
    assert set(WEIGHTED[c.env]) <= set(out)
    assert over(out, STEP_LIMIT[c.env], skip=NO_LIMIT[c.env]) == {}


def test_the_records_have_each_episode_end():
    """The records hold each way in which an episode of these tasks ends."""
    last = lambda name, key: gym_replay.load(name)[0][key][-1]
    assert last("plan_waypoint_seed0_goal", "terminated") and last("plan_waypoint_seed0_goal", "info_waypoints_completed") == 5
    assert last("plan_waypoint_seed0_zero", "truncated")
    assert last("static_obstacle_seed7_zero", "info_waypoint_reached") == 1
    assert last("static_obstacle_seed0_zero", "info_crashed") == 1
    assert len(gym_replay.load("static_obstacle_seed5_zero")[0]["rewards"]) == 1       # starts inside an area
    assert last("static_obstacle_seed0_random", "truncated")
    assert last("sector_cr_seed0_zero", "truncated") and len(gym_replay.load("sector_cr_seed0_zero")[0]["rewards"]) < 200
    turn = gym_replay.load("sector_cr_seed0_turn")[0]                                  # the step limit
    assert len(turn["rewards"]) == 200 and turn["truncated"][-1] and not np.any(turn["truncated"][:-1])
    assert np.all(last("sector_cr_ma_seed0_zero", "truncated"))
    assert not np.any(last("sector_cr_ma_seed0_random", "truncated"))
    assert last("horizontal_cr_seed0_zero", "terminated") and last("horizontal_cr_seed1_random", "truncated")


def test_ground_phase_of_the_records():
    """At 0 m BlueSky flies in the phase "ground": speed limit 89 m/s CAS, acceleration 2 m/s2."""
    for name in ("plan_waypoint_seed0_zero", "horizontal_cr_seed0_zero"):
        d, _ = gym_replay.load(name)
        assert np.all(d["alt"] == 0.0) and np.all(d["phase"][1:] == 1)       # 1 = GD
        assert np.all(d["vmax"][1:] == 89.0) and np.all(d["vmin"][1:] == 0.0) and np.all(d["axmax"][1:] == 2.0)
        assert d["cas"][0, 0] == 150.0 and d["cas"][-1, 0] == pytest.approx(89.0, abs=1e-9)
    d, _ = gym_replay.load("horizontal_cr_seed0_zero")
    assert np.all(d["simdt"][1:] == 5.0)


def test_kwikpos_has_the_bits_of_bluesky(golden):
    prim = golden("primitives2.npz")
    lat, lon = gen.kwikpos(prim["pos_lat"], prim["pos_lon"], prim["pos_qdr"], prim["pos_dist_nm"])
    assert np.array_equal(lat, prim["pos_lat2"]) and np.array_equal(lon, prim["pos_lon2"])


def test_generators_take_a_seed_and_a_generator(case):
    for env in gym_cases.ENVS:
        task = case(f"{env}_seed0_zero").task
        a, b = task.generate(3), task.generate(np.random.RandomState(3))
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        c, d = task.generate(np.random.default_rng(3)), task.generate(np.random.default_rng(3))
        assert all(np.array_equal(x, y) for x, y in zip(c, d))
        assert not all(np.array_equal(x, y) for x, y in zip(a, c))
        pool = task.make_pool(3, np.random.default_rng(0))
        assert all(leaf.shape[0] == 3 for leaf in jax.tree.leaves(pool))


def test_sector_cr_raises_above_the_aircraft_maximum():
    assert int(sector_cr.SectorCRTask().generate(0).n_ac) == 11
    with pytest.raises(ValueError, match="11 aircraft"):
        sector_cr.SectorCRTask(max_aircraft=10).generate(0)
    with pytest.raises(ValueError, match="vertices"):
        sector_cr.SectorCRTask(max_vertices=4).generate(0)


# --------------------------------------------------------------------------
# wrappers
# --------------------------------------------------------------------------
gymnasium = pytest.importorskip("gymnasium")
pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test  # noqa: E402

from hijax_bluesky.extras.gymnasium_env import TaskEnv  # noqa: E402
from hijax_bluesky.extras.vector_env import TaskVectorEnv  # noqa: E402
from hijax_bluesky.extras.zoo import TaskParallelEnv  # noqa: E402

# The largest observation limit of STEP_LIMIT; the checks per value are above.
WRAPPER_LIMIT = at_least(2e-11)


def record_keys(d, prefix):
    return [k[len(prefix):] for k in d if k.startswith(prefix)]


@pytest.mark.parametrize("env", [e for e in gym_cases.ENVS if e != "sector_cr_ma"])
def test_gymnasium_wrapper_gives_the_recorded_episode(case, env):
    c = case(f"{env}_seed0_random")
    d = c.d
    wrapped = TaskEnv(c.task)
    wrapped._new_scenario = lambda: c.scenario
    assert wrapped.action_space.shape == d["actions"].shape[1:]
    assert np.array_equal(wrapped.action_space.low, c.meta["action_low"])
    obs, info = wrapped.reset(seed=0)
    assert list(obs) == record_keys(d, "obs_") and list(info) == record_keys(d, "info_")
    assert wrapped.observation_space.contains(obs)
    for k, action in enumerate(d["actions"]):
        for key in obs:
            assert obs[key].shape == d[f"obs_{key}"][k].shape
            assert np.allclose(obs[key], d[f"obs_{key}"][k], rtol=0, atol=WRAPPER_LIMIT), (k, key)
        obs, reward, terminated, truncated, info = wrapped.step(action)
        assert type(reward) is float and type(terminated) is bool and type(truncated) is bool
        assert abs(reward - d["rewards"][k]) <= WRAPPER_LIMIT
        assert terminated == d["terminated"][k] and truncated == d["truncated"][k], k
        for key in info:
            assert np.allclose(info[key], d[f"info_{key}"][k + 1], rtol=0, atol=WRAPPER_LIMIT, equal_nan=True), (k, key)
    assert terminated or truncated


def test_pettingzoo_wrapper_gives_the_recorded_episode(case):
    c = case("sector_cr_ma_seed0_zero")
    d = c.d
    env = TaskParallelEnv(c.task)
    env._new_scenario = lambda: c.scenario
    assert env.possible_agents == c.meta["agents"]
    assert env.observation_space("KL001").shape == (24,) and env.action_space("KL001").shape == (2,)
    obs, info = env.reset(seed=0)
    for k, action in enumerate(d["actions"]):
        for i, a in enumerate(env.possible_agents):
            assert obs[a].shape == (24,) and np.allclose(obs[a], d["obs"][k, i], rtol=0, atol=WRAPPER_LIMIT)
        assert env.agents == env.possible_agents
        obs, rewards, terminations, truncations, info = env.step(
            {a: action[i] for i, a in enumerate(env.possible_agents)})
        for i, a in enumerate(env.possible_agents):
            assert abs(rewards[a] - d["rewards"][k, i]) <= WRAPPER_LIMIT
            assert terminations[a] == d["terminated"][k, i] and truncations[a] == d["truncated"][k, i]
            assert list(info[a]) == record_keys(d, "info_")
            for key in info[a]:        # the info of the reference is the same for each agent
                assert abs(info[a][key] - d[f"info_{key}"][k + 1]) <= WRAPPER_LIMIT
    assert env.agents == [] and all(truncations.values())


def test_pettingzoo_api_of_sector_cr():
    parallel_api_test(TaskParallelEnv(sector_cr.SectorCRZooTask(n_agents=4, max_steps=40)), num_cycles=120)


@pytest.mark.parametrize("env", [e for e in gym_cases.ENVS if e != "sector_cr_ma"])
def test_vector_env_runs_the_task_with_resets(case, env):
    """The batch with auto-reset gives valid observations, and each episode ends inside the step limit."""
    task = case(f"{env}_seed0_zero").task
    venv = TaskVectorEnv(task, 3, n_scenarios=4, pool_seed=1)
    obs, info = venv.reset(seed=2)
    assert venv.observation_space.contains(obs)
    shape = tuple(task.action_spec[2])
    ended = np.zeros(3, int)
    for _ in range(task.max_steps + 1):
        obs, reward, terminated, truncated, info = venv.step(np.zeros((3,) + shape))
        assert venv.observation_space.contains(obs) and np.all(np.isfinite(reward))
        ended += terminated | truncated
    assert np.all(ended >= 1)


def test_sb3_wrappers_run_the_tasks(case):
    pytest.importorskip("stable_baselines3")
    from hijax_bluesky.extras.sb3_env import TaskSB3VecEnv, TaskZooSB3VecEnv

    task = sector_cr.SectorCRZooTask(n_agents=4, max_steps=6)
    venv = TaskZooSB3VecEnv(task, 2, n_scenarios=3, flatten=False)
    assert venv.observation_space.shape == (24,) and venv.num_envs == 8
    obs = venv.reset()
    done_seen = 0
    for _ in range(13):
        obs, reward, done, infos = venv.step(np.zeros((8, 2)))
        assert obs.shape == (8, 24) and np.all(np.isfinite(obs)) and reward.shape == (8,)
        done_seen += int(done.sum())
    assert done_seen == 16                                   # 2 ends of 2 episodes of 4 agents

    single = case("plan_waypoint_seed0_zero").task
    venv = TaskSB3VecEnv(TaskVectorEnv(single, 2, n_scenarios=3), flatten=True)
    obs = venv.reset()
    assert obs.shape == (2, 20)
    obs, reward, done, infos = venv.step(np.zeros((2, 1)))
    assert obs.shape == (2, 20) and np.all(np.isfinite(obs))
