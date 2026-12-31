"""The BlueSky Gym tasks against recorded BlueSky episodes (P3 and P4 merge).

Tasks: plan_waypoint, static_obstacle, sector_cr (single agent), sector_cr (multi
agent, PettingZoo), horizontal_cr and merge. Records: ``tests/golden/gym_*.npz``
(``scripts/record_golden_gym.py``), 36 old + 10 merge episodes with one state per
simulator update. The old 36-name manifest stays fixed.

- Scenario: the generator with the seed of the record gives the recorded scenario, same bits.
  Where NumPy uses AVX-512 the limit is ``backend.SCENARIO_LIMIT_AVX512`` (see ``backend.py``).
  Only this test uses the generator. The flight, decision and wrapper tests start from the
  recorded scenario (``gym_cases.Case.scenario``; user decision 2026-12-27, D39).
- Flight in plain JAX: the state and the performance values of each update have the same bits
  as BlueSky in the old 36 episodes. Merge has measured last-bit exceptions in ``hdg``,
  ``ap_trk``, ``tgt_hdg`` (D23), ``curlegdir``, ``lat``, ``lon``, ``turndist`` and in the check
  ``intruder_position_after_route_end`` (D29), and uses the limits below. In the default run: one
  episode per task, the first ``EAGER_UPDATES`` updates. All updates of all episodes: marked ``slow``.
  This is not true for each episode. The sine and the cosine of JAX (CPU) and of NumPy differ by
  1 ulp (unit in the last place) in about 0.15 % of the arguments (1,451 and 1,374 of 1,000,000
  values, laptop). The position update rounds most of these differences away. In 2 of 248 new
  episodes of a check on DAIC (horizontal_cr seed 33) the longitude of one aircraft differs by
  1 ulp (8.9e-16 deg) from update 265 on (2026-12-26).
- Flight and decisions with ``jit``: equal end flags, equal integer values, and float values
  inside the limits below.
- The Gymnasium and PettingZoo wrappers give the recorded episode, with the keys of the reference.

Limits: about 10 times the largest value measured on the laptop CPU, rounded up to one digit
(``scripts/measure_gym_tasks.py``). The values of the old 36 episodes are in
``results/gym_tasks_laptop_cpu_2026-12-27_p3d.json``; merge uses the extended measurement and
approved limits in ``results/p4_extended40_limits.json`` and ``results/p4_extended40_approved.json``.
The rule is applied to each key again when an episode is added (15 limits of sector_cr were not,
and a check on DAIC found it). The old limits were approved on 2026-12-27; the merge
limits were applied in D28 and approved in D29 (``docs/DECISIONS.md``). Five merge observation
limits come from a later episode, seed 364 with the policy random (D37,
``results/p4_seed364_limits.json``).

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
Merge also checks intruder heading error times the waypoint distance frozen at the last LNAV-on
update, and post-route position error times that distance divided by the distance flown since
route end (``gym_replay.MergeRouteChecks``). The position error of the last LNAV-on row is removed.
On a GPU a float difference below ``backend.GPU_LIMIT`` passes (``backend.at_least``). End flags,
counts and the scenario of the generator (NumPy) stay exact.
"""
import jax
import numpy as np
import pytest

import gym_cases
import gym_replay
import backend
from backend import at_least
from hijax_bluesky.tasks import gen, sector_cr
from hijax_bluesky.tasks.merge import MergeTask

FILES = gym_cases.FILES                         # the immutable P3 manifest
ALL_FILES = FILES + gym_cases.MERGE_FILES
FAST = [f"{env}_seed0_random" for env in gym_cases.ENVS] + ["merge_seed0_runway"]
EAGER_UPDATES = 300

# Largest permitted difference to BlueSky with ``jit``, per value. A key that is not here must be 0.
# Old limits approved on 2026-12-27; merge limits applied in D28, approved in D29 and D37.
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
    "merge": {"lat": 4e-10, "lon": 2e-10, "hdg": 2e-7, "tas": 4e-11, "cas": 3e-11,
              "selspd": 3e-11, "ap_trk": 2e-7, "distflown": 5e-8, "ap_tas": 4e-11,
              "tgt_hdg": 2e-7, "tgt_tas": 4e-11, "drag": 2e-8, "max_thrust": 3e-9,
              "thrust": 2e-8, "fuelflow": 2e-13, "turndist": 6e-10, "curlegdir": 2e-11,
              "intruder_heading_times_distance": 2e-5, "intruder_position_after_route_end": 2e-8},
}
# Plain JAX has measured heading/route-bearing differences for merge only. The
# values are the R2 limits of results/p4_extended40_limits.json (approved in D29), not bit equality.
PLAIN_FLIGHT_LIMIT = {
    "merge": {"lat": 4e-12, "lon": 3e-13, "hdg": 2e-9, "ap_trk": 2e-9, "tgt_hdg": 2e-9,
              "turndist": 7e-10, "curlegdir": 2e-11,
              "intruder_heading_times_distance": 6e-6, "intruder_position_after_route_end": 2e-8},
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
    "merge": {"obs_airspeed": 4e-11, "obs_waypoint_distance": 2e-13,
              # The next five: R2 on seed 364, policy random (D37). An intruder is 25.9 m from its
              # waypoint when its route ends, where the round-off of the bearing is large.
              "obs_x_r": 2e-12, "obs_y_r": 2e-12, "obs_vx_r": 3e-10, "obs_vy_r": 4e-10,
              "obs_intruder_distance": 5e-12, "obs_track_times_speed": 1e-8,
              "obs_drift_times_distance": 7e-8, "reward_times_distance": 7e-9,
              "total_reward_times_distance": 4e-9, "average_drift_times_distance": 4e-8,
              "end_lat": 4e-10, "end_lon": 2e-10, "end_hdg": 2e-7, "end_tas": 4e-11,
              "end_cas": 3e-11, "end_selspd": 3e-11, "end_ap_trk": 2e-7, "end_distflown": 5e-8},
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
    "merge": _DRIFT + _TRACK + _REWARD,
}
# The weighted values that the replay of a task must give (a missing one would leave ``NO_LIMIT`` values unchecked).
_SUMS = ("reward_times_distance", "total_reward_times_distance", "average_drift_times_distance")
WEIGHTED = {
    "plan_waypoint": ("obs_drift_times_distance",),
    "static_obstacle": ("obs_drift_times_distance",) + _SUMS,
    "sector_cr": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
    "sector_cr_ma": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
    "horizontal_cr": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
    "merge": ("obs_drift_times_distance", "obs_track_times_speed") + _SUMS,
}
# The route values that the flight replay of merge must give. The names are written here and not read
# from the replay: a field that the replay leaves out must make a test fail.
ROUTE_FIELDS = ("swlnav", "actwp_lat", "actwp_lon", "swlastwp", "swvnav", "turndist", "curlegdir")
FLIGHT_REQUIRED = {"merge": ROUTE_FIELDS + ("intruder_heading_times_distance",
                                            "intruder_position_after_route_end")}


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
    watched = np.lib.introspect.opt_func_info(func_name=backend.GENERATOR_FUNCTIONS, signature="d")
    assert set(watched) == {"arcsin", "arctan2", "sin", "cos", "exp", "power"}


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
    assert len(gym_cases.MERGE_FILES) == 10
    assert len(gym_cases.VERTICAL_FILES) == 25             # tests in test_vertical_tasks.py
    expected = {f"gym_{name}.npz" for name in ALL_FILES + gym_cases.VERTICAL_FILES}
    actual = {path.name for path in gym_replay.GOLDEN.glob("gym_*.npz")}
    assert len(actual) == 71
    # Compare names, not just counts: an absent or extra golden file fails here.
    assert actual == expected


@pytest.mark.parametrize("name", ALL_FILES)
def test_generator_gives_the_scenario_of_bluesky(case, name):
    limit = backend.scenario_limit()                                          # NumPy only: no GPU rule
    c = case(name)
    assert {k: v for k, v in c.scenario_differences().items() if v > limit} == {}
    # The two scenarios have the same type and sizes, so both use the same compiled code.
    assert type(c.generated) is type(c.scenario) and c.generated is not c.scenario
    kind = lambda s: [(np.asarray(v).shape, np.asarray(v).dtype) for v in s]
    assert kind(c.generated) == kind(c.scenario)


@pytest.mark.parametrize("name", FAST)
def test_flight_in_plain_jax_is_inside_its_limits(case, name):
    c = case(name)
    out = c.flight(False, EAGER_UPDATES)
    assert out["updates"] >= min(EAGER_UPDATES, len(c.d["simt"]) - 1)
    assert set(FLIGHT_REQUIRED.get(c.env, ())) <= set(out)
    assert over(out, PLAIN_FLIGHT_LIMIT.get(c.env, {})) == {}


@pytest.mark.slow
@pytest.mark.parametrize("name", ALL_FILES)
def test_flight_in_plain_jax_is_inside_its_limits_all_updates(case, name):
    c = case(name)
    out = c.flight(False)
    assert out["updates"] == len(c.d["simt"]) - 1
    assert set(FLIGHT_REQUIRED.get(c.env, ())) <= set(out)
    assert over(out, PLAIN_FLIGHT_LIMIT.get(c.env, {})) == {}


@pytest.mark.parametrize("name", ALL_FILES)
def test_flight_with_jit_is_inside_the_limits(case, name):
    c = case(name)
    out = c.flight(True)
    assert out["updates"] == len(c.d["simt"]) - 1
    assert set(FLIGHT_REQUIRED.get(c.env, ())) <= set(out)
    assert over(out, FLIGHT_LIMIT[c.env]) == {}


@pytest.mark.parametrize("name", ALL_FILES)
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
    assert last("merge_seed0_zero", "truncated") and len(gym_replay.load("merge_seed0_zero")[0]["rewards"]) == 50
    assert last("merge_seed0_runway", "terminated") and last("merge_seed0_runway", "info_faf_reach") == 2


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

# Common wrapper tolerance, not the largest STEP_LIMIT value; per-value checks are above.
WRAPPER_LIMIT = at_least(2e-11)


def record_keys(d, prefix):
    if prefix == "obs_" and "obs_keys" in d:
        return [str(k) for k in d["obs_keys"]]
    return [k[len(prefix):] for k in d if k.startswith(prefix)
            and k != "obs_keys" and not k.startswith("obs_dtype_")]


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


def test_merge_gymnasium_wrapper_gives_the_runway_episode(case):
    c = case("merge_seed0_runway")
    d = c.d
    wrapped = TaskEnv(c.task)
    wrapped._new_scenario = lambda: c.scenario
    obs, info = wrapped.reset(seed=0)
    assert list(obs) == record_keys(d, "obs_") and list(info) == record_keys(d, "info_")
    assert wrapped.observation_space.contains(obs)
    for k, action in enumerate(d["actions"]):
        for key in obs:
            assert obs[key].shape == d[f"obs_{key}"][k].shape
            assert np.allclose(obs[key], d[f"obs_{key}"][k], rtol=0, atol=WRAPPER_LIMIT, equal_nan=True), (k, key)
        obs, reward, terminated, truncated, info = wrapped.step(action)
        assert type(reward) is float and type(terminated) is bool and type(truncated) is bool
        assert abs(reward - d["rewards"][k]) <= WRAPPER_LIMIT
        assert terminated == d["terminated"][k] and truncated == d["truncated"][k], k
        for key in info:
            assert np.allclose(info[key], d[f"info_{key}"][k + 1], rtol=0, atol=WRAPPER_LIMIT, equal_nan=True), (k, key)
    assert terminated and not truncated
    assert float(obs["faf_reached"][0]) == 1.0 and info["faf_reach"] == 2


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


def test_merge_vector_env_equals_loop_of_single_wrappers():
    """The batch and single wrappers agree through final and fresh auto-reset rows."""
    task = MergeTask(max_steps=2)
    pool = task.make_pool(2, np.random.default_rng(4))
    venv = TaskVectorEnv(task, 2, pool=pool)
    singles = [TaskEnv(task), TaskEnv(task)]

    def scenario_at(i):
        return jax.tree.map(lambda x: x[i], pool)

    def set_scenario(env, i):
        env._new_scenario = lambda: scenario_at(i)

    def check(values, recorded, index=None):
        for key in values:
            want = recorded[key] if index is None else recorded[key][index]
            assert np.allclose(values[key], want, rtol=0, atol=WRAPPER_LIMIT, equal_nan=True), key

    vobs, vinfo = venv.reset(seed=2)
    ids = venv.scenario_id.copy()
    for i, single in enumerate(singles):
        set_scenario(single, ids[i])
        obs, info = single.reset()
        check(obs, vobs, i)
        check(info, vinfo, i)

    actions = np.array([[0.2, -0.1], [-0.3, 0.4]])
    ended_seen = reset_seen = 0
    for _ in range(4):
        vobs, vreward, vterm, vtrunc, vinfo = venv.step(actions)
        new_ids = venv.scenario_id.copy()
        for i, single in enumerate(singles):
            obs, reward, terminated, truncated, info = single.step(actions[i])
            assert bool(terminated) == bool(vterm[i]) and bool(truncated) == bool(vtrunc[i])
            assert abs(reward - vreward[i]) <= WRAPPER_LIMIT
            ended = terminated or truncated
            if ended:
                ended_seen += 1
                check(obs, vinfo["final_obs"][i])
                check(info, vinfo["final_info"], i)
                set_scenario(single, new_ids[i])
                fresh_obs, fresh_info = single.reset()
                check(fresh_obs, vobs, i)
                check(fresh_info, vinfo, i)
                reset_seen += 1
            else:
                check(obs, vobs, i)
                check(info, vinfo, i)
    assert ended_seen >= 2 and reset_seen >= 2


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
