"""The tasks descent and vertical_cr against recorded BlueSky episodes (plan step P5b).

Records: 25 files ``tests/golden/gym_{descent,vertical_cr}_*.npz``, 12 of descent and 13 of vertical_cr, one state per
simulator update (``scripts/record_golden_gym.py``). The helpers are those of ``test_gym_tasks.py``:

- Scenario: the generator gives the recorded scenario, same bits (AVX-512: ``backend.scenario_limit``).
  The other tests start from the recorded scenario (D39).
- Flight in plain JAX: the same bits as BlueSky at each update, with the vertical state, its targets,
  the flight phase and the capture flag. One exception, the longitude of an intruder
  (``PLAIN_FLIGHT_LIMIT``). Default run: two episodes, the first ``EAGER_UPDATES``
  updates. All updates of all episodes: marked ``slow``.
- Flight and decisions with ``jit``: phase, speed limits, capture flag, end flags and counts are
  equal. The float values are inside the limits below. A value with no limit must be equal.
- Decisions in plain JAX, on the recorded flight: the same bits, except the values of the intruders that
  use an angle (``PLAIN_STEP_LIMIT``).
- Rules that an episode cannot show at the exact limit have a small test of their own.

Limits: rule R2, 10 times the largest value measured on the laptop CPU, rounded up to one digit, on
24 records (all but seed 1021) and 80 more episodes (seeds 100 to 119, ``random`` and ``land``):
``results/p5b_measure104.json``. Approved by the user on 2026-12-30: with ``jit`` D50,
plain JAX D49 (``docs/DECISIONS.md``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import backend
import gym_cases
import gym_replay
from backend import GPU
from hijax_bluesky.tasks import base, gen, vertical
from hijax_bluesky.tasks.vertical import DescentTask, VerticalCRTask
from test_gym_tasks import COUNTS, over, record_keys

FILES = gym_cases.VERTICAL_FILES
FAST = ("descent_seed0_down", "vertical_cr_seed0_random")
EAGER_UPDATES = 300
TASKS = {"descent": DescentTask, "vertical_cr": VerticalCRTask}

# With ``jit``. Units: deg, m, m/s, m/s2, N, kg/s. The observation values have no unit.
FLIGHT_LIMIT = {
    "descent": {"reset_tas": 4e-12, "lat": 8e-14, "tas": 2e-11, "cas": 2e-11, "ax": 2e-13, "distflown":
        2e-9, "vs": 3e-13, "selalt": 8e-11, "ap_tas": 5e-12, "tgt_tas": 2e-11, "tgt_alt": 2e-11, "tgt_vs":
        6e-13, "drag": 6e-9, "max_thrust": 7e-9, "thrust": 2e-8, "fuelflow": 2e-13, "axmax": 2e-13},
    "vertical_cr": {"reset_tas": 4e-12, "lon": 3e-13, "tas": 2e-11, "cas": 2e-11, "ax": 2e-13, "distflown":
        5e-9, "vs": 5e-13, "selalt": 8e-11, "ap_tas": 5e-12, "tgt_tas": 2e-11, "tgt_alt": 2e-11, "tgt_vs":
        6e-13, "drag": 6e-9, "max_thrust": 7e-9, "thrust": 2e-8, "fuelflow": 2e-13, "axmax": 2e-13},
}
# Plain JAX. The cosine or sine of JAX differs from NumPy by 1 ulp for some arguments, and in 9 of the 52
# vertical_cr episodes one of them moves the longitude of one intruder (largest 1.7e-15 deg; never the
# agent). Two of the 9 are records: seed 2 with ``random`` and with ``land``.
PLAIN_FLIGHT_LIMIT = {
    "vertical_cr": {"lon": 2e-14},
}
# Plain JAX, the values of a decision on the recorded flight. Only the angles to the intruders and the values made
# with them differ: a sine, cosine or arctangent of JAX and of NumPy or C++ differs by 1 ulp for some arguments.
# Measured on 136 episodes, 7,852 decisions (``results/p5b_plain_decisions.json``), rule R2. Approved by
# the user on 2026-12-31 (D56). Descent and each other value: equal.
# ``obs_vy_r``: 0 in those episodes. With an intruder at heading -90.00000000000001 deg the cosine differs by 1 ulp of
# a value near 0. Largest 9.9e-32 on the 458 headings of 4,000 scenarios with 4,000 random speeds each, rule R2 (D58).
PLAIN_STEP_LIMIT = {
    "vertical_cr": {"obs_x_r": 2e-15, "obs_y_r": 1e-15, "obs_vx_r": 5e-15, "obs_vy_r": 1e-30,
                    "obs_intruder_distance": 3e-15, "obs_track_times_speed": 2e-12},
}
STEP_LIMIT = {
    "descent": {"obs_altitude": 3e-15, "obs_vz": 4e-14, "obs_target_altitude": 2e-15, "obs_runway_distance":
        8e-14, "end_lat": 8e-14, "end_tas": 2e-11, "end_cas": 2e-11, "end_ax": 6e-14, "end_distflown": 2e-9,
        "end_vs": 2e-13, "end_selalt": 8e-11},
    "vertical_cr": {"obs_altitude": 3e-15, "obs_vz": 4e-14, "obs_target_altitude": 2e-15,
        "obs_runway_distance": 1e-14, "obs_x_r": 2e-14, "obs_y_r": 7e-15, "obs_vx_r": 1e-13, "obs_vy_r":
        5e-14, "obs_intruder_distance": 4e-14, "obs_altitude_difference": 5e-15, "obs_vz_difference": 2e-13,
        "obs_track_times_speed": 2e-11, "end_lon": 3e-13, "end_tas": 2e-11, "end_cas": 2e-11, "end_ax":
        8e-14, "end_distflown": 5e-9, "end_vs": 2e-13, "end_selalt": 8e-11},
}
# As in ``test_gym_tasks``: a state value at the end of a decision that has no own limit takes the flight limit.
for _env, _limits in STEP_LIMIT.items():
    for _field in gym_replay.STATE + gym_replay.MERGE_VERTICAL_STATE:
        if _field in FLIGHT_LIMIT[_env]:
            _limits.setdefault(f"end_{_field}", FLIGHT_LIMIT[_env][_field])
# Values that no round-off may move, on a GPU too.
DISCRETE = ("phase", "vmin", "vmax", "swaltsel")
# The names that the flight replay must give. They are written here and not read from the replay:
# a field that the replay leaves out must make a test fail.
FLIGHT_REQUIRED = DISCRETE + (
    "lat", "lon", "hdg", "tas", "cas", "ax", "selspd", "ap_trk", "distflown", "alt", "vs", "selalt", "selvs",
    "ap_tas", "ap_vs", "tgt_hdg", "tgt_alt", "tgt_tas", "tgt_vs", "drag", "max_thrust", "thrust", "fuelflow",
    "axmax", "vs_signs", "reset_alt", "reset_vs", "reset_selalt", "reset_selvs", "reset_tas", "reset_cas")
_OWN = ("obs_altitude", "obs_vz", "obs_target_altitude", "obs_runway_distance", "info_final_altitude",
        "reward", "total_reward", "terminated", "truncated", "end_alt", "end_vs", "end_selalt", "end_selvs")
STEP_REQUIRED = {"descent": _OWN, "vertical_cr": _OWN + (
    "obs_x_r", "obs_y_r", "obs_vx_r", "obs_vy_r", "obs_intruder_distance", "obs_track_times_speed",
    "obs_altitude_difference", "obs_vz_difference", "info_total_intrusions")}
NO_LIMIT = ("obs_cos_track", "obs_sin_track")      # checked as ``obs_track_times_speed``, see test_gym_tasks


@pytest.fixture(scope="module")
def case():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = gym_cases.Case(name)
        return cache[name]
    return get


def check_flight(c, out, limits):
    assert set(FLIGHT_REQUIRED) <= set(out)
    assert {k: out[k] for k in DISCRETE if out[k]} == {}
    if not GPU:
        assert out["vs_signs"] == 0                # -0.0 and 0.0 are not the same
    assert over(out, limits, skip=("vs_signs",)) == {}


# --------------------------------------------------------------------------
# against the records
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", FILES)
def test_generator_gives_the_scenario_of_bluesky(case, name):
    c, limit = case(name), backend.scenario_limit()
    assert {k: v for k, v in c.scenario_differences().items() if v > limit} == {}
    kind = lambda s: [(np.asarray(v).shape, np.asarray(v).dtype) for v in s]
    assert type(c.generated) is type(c.scenario) and c.generated is not c.scenario
    assert kind(c.generated) == kind(c.scenario)


def test_generator_at_the_edges_of_its_random_ranges(golden):
    """Seeds where one draw is at the edge of its range. A range that is wrong by 1 changes few seeds, and
    none of the seeds of the episodes: 1534 start altitude, 1988 target, 40 angle, 1 distance (cpa),
    12 time, 377 and 3298 late altitude difference, 485 early altitude difference.
    """
    d = golden("resets_vertical_cr.npz")
    assert d["seeds"].tolist() == [1, 12, 40, 377, 485, 1534, 1988, 3298]
    for i, seed in enumerate(d["seeds"]):
        rs = np.random.RandomState(int(seed))
        scenario = VerticalCRTask().generate(rs)
        for field, value in scenario._asdict().items():
            assert gym_replay.worst(value, d[field][i]) <= backend.scenario_limit(), (int(seed), field)
        assert rs.rand() == d["next_draw"][i], int(seed)


@pytest.mark.parametrize("name", FAST)
def test_flight_in_plain_jax(case, name):
    c = case(name)
    out = c.flight(False, EAGER_UPDATES)
    assert out["updates"] >= min(EAGER_UPDATES, len(c.d["simt"]) - 1)
    check_flight(c, out, PLAIN_FLIGHT_LIMIT.get(c.env, {}))


@pytest.mark.slow
@pytest.mark.parametrize("name", FILES)
def test_flight_in_plain_jax_all_updates(case, name):
    c = case(name)
    out = c.flight(False)
    assert out["updates"] == len(c.d["simt"]) - 1
    check_flight(c, out, PLAIN_FLIGHT_LIMIT.get(c.env, {}))


@pytest.mark.parametrize("name", FILES)
def test_flight_with_jit_is_inside_the_limits(case, name):
    c = case(name)
    out = c.flight(True)
    assert out["updates"] == len(c.d["simt"]) - 1
    check_flight(c, out, FLIGHT_LIMIT[c.env])


@pytest.mark.parametrize("name", FILES)
def test_decisions_with_jit_are_those_of_bluesky(case, name):
    c = case(name)
    out = c.steps()
    assert set(STEP_REQUIRED[c.env]) <= set(out)
    assert out["terminated"] == 0 and out["truncated"] == 0 and out["decisions"] == len(c.d["rewards"])
    assert out.get("info_total_intrusions", 0) == 0
    assert over(out, STEP_LIMIT[c.env], skip=NO_LIMIT) == {}


@pytest.mark.parametrize("name", FILES)
def test_decisions_in_plain_jax_on_the_recorded_flight(case, name):
    """The flight has its own plain test. Here ``step`` gets the recorded aircraft, so each decision is fast."""
    c = case(name)
    out = gym_replay.decisions_on_record(c.task, c.scenario, c.d, c.n)
    assert set(STEP_REQUIRED[c.env]) <= set(out)
    assert out["terminated"] == 0 and out["truncated"] == 0 and out["decisions"] == len(c.d["rewards"])
    assert over(out, PLAIN_STEP_LIMIT.get(c.env, {}), skip=NO_LIMIT) == {}


def test_the_records_reach_the_rules():
    """All phases, both ways to end, the ceiling, a capture, a negative limited speed, intrusions."""
    d = {name: gym_replay.load(name)[0] for name in FILES}
    phases = set(np.concatenate([x["phase"][1:].ravel() for x in d.values()]).astype(int))
    assert phases == set(range(7))
    for x in d.values():
        assert x["terminated"][-1] and not np.any(x["truncated"]) and np.all(x["simdt"][1:] == 1.0)
        assert not np.any(x["swvnav"]) and np.all(np.isnan(x["swaltsel"][0]))
    crash = [name for name, x in d.items() if x["info_final_altitude"][-1] == -100 and x["alt"][-1, 0] == 0.0]
    assert {"descent_seed0_down", "vertical_cr_seed0_down", "descent_seed0_land", "vertical_cr_seed0_random"} <= set(crash)
    assert d["descent_seed1_land"]["info_final_altitude"][-1] == d["descent_seed1_land"]["alt"][-1, 0] > 0
    for env in TASKS:
        assert d[f"{env}_seed0_up"]["alt"][-1, 0] == 11060.0
        assert d[f"{env}_seed0_up"]["selalt"][-1, 0] > 11060.0
        assert d[f"{env}_seed0_double"]["tgt_vs"][1:, 0].min() < -0.4
        assert d[f"{env}_seed0_double"]["selvs"][:, 0].max() == 25.0      # action 2, not clipped
        assert d[f"{env}_seed5724_zero"]["alt"][0, 0] == 3048.0           # exactly 10,000 ft
    vs, alt = d["descent_seed0_land"]["vs"][:, 0], d["descent_seed0_land"]["alt"][:, 0]
    assert np.any((vs == 0) & np.signbit(vs)) and np.any(alt < 304.8)
    start = d["vertical_cr_seed0_zero"]["vs"][0, 1:]
    assert start.min() < 0 < start.max() < 1e-7
    assert d["vertical_cr_seed0_zero"]["info_total_intrusions"][-1] == 2


# --------------------------------------------------------------------------
# rules at their exact limit
# --------------------------------------------------------------------------
def test_end_rule_and_its_order():
    # The smallest steps that a flight can give: the distance is 200 minus a value near 200, and the
    # altitude has 6 decimals. (XLA takes 5e-324, the next float after 0, as 0.)
    up, down, low = 200.0 - np.nextafter(200.0, 0.0), 200.0 - np.nextafter(200.0, 300.0), 1e-6
    runway = jnp.array([10.0, up, 0.0, down, 10.0, 0.0, -5.0, 10.0])
    alt = jnp.array([900.0, 900.0, 900.0, 900.0, 0.0, 0.0, 0.0, low])
    reward, crash, landed = vertical.end_rule(runway, alt, 1500.0)
    assert crash.tolist() == [False, False, False, False, True, True, True, False]      # a crash comes first
    assert landed.tolist() == [False, False, True, True, False, False, False, False]
    near = 600.0 * (-5/3000)
    assert np.array_equal(reward, [near, near, 900.0 * (-50/3000), 900.0 * (-50/3000), -100, -100, -100, (1500.0 - low) * (-5/3000)])


def test_intrusion_rule_is_strict_on_both_limits():
    near, margin = np.nextafter(5.0, 0.0), 304.8
    assert vertical.VERTICAL_MARGIN == margin
    dist = jnp.array([near, 5.0, near, near, near, near, 5.0])
    dalt = jnp.array([0.0, 0.0, margin, -margin, np.nextafter(margin, 0), -np.nextafter(margin, 0), margin])
    assert vertical.intrusions(dist, dalt).tolist() == [True, False, False, False, True, True, False]


def still(task, scenario, action=0.0, state=None, **replace):
    """One decision with no flight: ``dt`` is 0 and the action keeps the altitude."""
    first = task.reset(scenario)[0] if state is None else state
    first = first._replace(**replace)
    row = np.zeros((task.n_slots, 1))
    row[0] = action
    return task.step(first, scenario, row)


def crowd(close, dalt=0.0):
    """The agent 100 km before the end, with ``close`` intruders at 3 NM and the others at 20 NM."""
    lat0, lon0 = 52.0, 4.0 + 100.0 / (111.32 * np.cos(np.radians(52.0)))
    lat, lon, alt = [lat0], [lon0], [2500.0]
    for i in range(vertical.NUM_INTRUDERS):
        la, lo = gen.kwikpos(lat0, lon0, 70.0 * i, 3.0 if i < close else 20.0)
        lat.append(la), lon.append(lo), alt.append(2500.0 + dalt)
    n = len(lat)
    return vertical.Scenario(np.array(lat), np.array(lon), np.full(n, 90.0), np.full(n, 150.0), np.array(alt),
                             np.zeros(n), np.array([2500.0]))


@pytest.mark.parametrize("close, dalt, count", [(0, 0.0, 0), (1, 0.0, 1), (3, -300.0, 3), (5, 300.0, 5), (5, 304.8, 0)])
def test_each_close_intruder_counts_and_costs_50(close, dalt, count):
    task = VerticalCRTask(action_frequency=1, dt=0.0)
    state, out = still(task, crowd(close, dalt), total_intrusions=jnp.asarray(4, jnp.int32))
    assert int(out.info["total_intrusions"][0]) == 4 + count and float(out.reward[0]) == -50.0 * count
    assert not bool(out.done) and float(out.info["final_altitude"][0]) == 0.0


@pytest.mark.parametrize("env", TASKS)
def test_step_limit_truncates_and_does_not_terminate(env):
    task = TASKS[env](dt=0.0)
    assert task.max_steps == 300
    start = task.generate(0)._replace(lon=np.full(task.n_slots, 5.0))          # 68 km past the point
    state, out = still(task, start, steps=jnp.asarray(298, jnp.int32))
    assert not bool(out.truncated[0]) and not bool(out.done) and bool(task.active(state)[0])
    state, out = still(task, start, state=state)
    assert bool(out.truncated[0]) and not bool(out.terminated[0]) and bool(out.done)
    assert int(state.steps) == 300 and not np.any(task.active(state))
    assert float(out.info["final_altitude"][0]) == 0.0


def test_vertical_cr_starts_past_the_end_rule_and_does_not_end():
    """The runway distance at the reset is below 0. The rule runs only after a decision."""
    task = VerticalCRTask()
    scenario = task.generate(0)
    state, obs, info = task.reset(scenario)
    start_km = float(obs["runway_distance"][0, 0]) * 200 + 100
    assert -0.02 < start_km < 0.0 and not bool(state.done) and info["final_altitude"][0] == 0
    row0 = gym_replay.load("vertical_cr_seed0_zero")[0]
    assert len(row0["rewards"]) == 79


# --------------------------------------------------------------------------
# generator and commands
# --------------------------------------------------------------------------
# The next ``np.random.rand()`` of BlueSky after the reset with seeds 0 and 1: the generator takes
# each random value that the reference takes, also those of the ADS-B model.
NEXT_DRAW = {"descent": (0.6027633760716439, 0.00011437481734488664), "vertical_cr": (0.46147936225293185, 0.8027575039373649)}


@pytest.mark.parametrize("env", TASKS)
def test_generator_leaves_the_random_stream_where_bluesky_leaves_it(env):
    for seed, value in enumerate(NEXT_DRAW[env]):
        rs = np.random.RandomState(seed)
        TASKS[env]().generate(rs)
        assert rs.rand() == value


@pytest.mark.parametrize("env", TASKS)
def test_generator_takes_a_seed_and_a_generator(env):
    task = TASKS[env]()
    same = lambda x, y: all(np.array_equal(a, b) for a, b in zip(x, y, strict=True))
    assert same(task.generate(3), task.generate(np.random.RandomState(3)))
    assert same(task.generate(np.random.default_rng(3)), task.generate(np.random.default_rng(3)))
    assert not same(task.generate(3), task.generate(np.random.default_rng(3)))
    pool = task.make_pool(3, np.random.default_rng(0))
    assert all(leaf.shape[0] == 3 for leaf in pool)


def test_conflict_vertical_speed_signs():
    f = gen.conflict_vertical_speed
    assert f(0.0, 1304.8, 100.0) == -10.0 and f(0.0, -1304.8, 100.0) == 10.0          # towards the target
    assert f(0.0, 104.8, 100.0) == 2.0 and f(0.0, -104.8, 100.0) == -2.0              # inside: away
    assert f(3.0, 0, 100.0) == 3.0 and f(3.0, 1304.8, 100.0) == -7.0


def test_only_the_agent_takes_the_action():
    task = VerticalCRTask()
    ac = task.reset(task.generate(0))[0].ac
    new = task.command(ac, np.full((task.n_slots, 1), -0.5))
    assert float(new.selvs[0]) == -6.25 and float(new.selalt[0]) == max(float(ac.alt[0]) - 22500.0, 0.0)
    assert np.array_equal(new.selvs[1:], ac.selvs[1:]) and np.array_equal(new.selalt[1:], ac.selalt[1:])


# --------------------------------------------------------------------------
# helpers of the replay
# --------------------------------------------------------------------------
def test_replay_sees_a_wrong_value_of_each_vertical_field():
    fields = ("alt", "vs", "selalt", "selvs", "ap_tas", "ap_vs", "tgt_hdg", "tgt_alt", "tgt_tas", "tgt_vs",
              "phase", "vmin", "vmax", "swaltsel", "axmax", "drag")
    c = gym_cases.Case("vertical_cr_seed0_random")
    good = c.flight(True, 1)
    c.d = dict(c.d, **{f: c.d[f].copy() for f in fields})
    for f in fields:
        c.d[f][3, 2] += 0.5                                  # update 3, intruder 2
    c.d["vs"][5, 1] = -c.d["vs"][5, 1]                       # 0.0 -> -0.0
    bad = c.flight(True, 1)
    for f in fields:
        assert good[f] < 1e-6 and bad[f] == pytest.approx(0.5, abs=1e-6), f
    assert good["vs_signs"] == 0 and bad["vs_signs"] == 1
    c.d["swaltsel"] = np.nan_to_num(c.d["swaltsel"])         # a value where BlueSky has none
    with pytest.raises(AssertionError, match="row 0"):
        c.flight(True, 1)


# --------------------------------------------------------------------------
# wrappers
# --------------------------------------------------------------------------
gymnasium = pytest.importorskip("gymnasium")

from hijax_bluesky.extras.gymnasium_env import TaskEnv  # noqa: E402
from hijax_bluesky.extras.vector_env import TaskVectorEnv  # noqa: E402
from test_gym_tasks import WRAPPER_LIMIT  # noqa: E402


@pytest.mark.parametrize("name", ["descent_seed0_land", "descent_seed1_land", "vertical_cr_seed0_random", "vertical_cr_seed0_land"])
def test_gymnasium_wrapper_gives_the_recorded_episode(case, name):
    c = case(name)
    d, env = c.d, TaskEnv(c.task)
    env._new_scenario = lambda: c.scenario
    assert env.action_space.shape == d["actions"].shape[1:] == (1,)
    assert np.array_equal(env.action_space.low, c.meta["action_low"]) and np.array_equal(env.action_space.high, c.meta["action_high"])
    close = lambda x, y: np.allclose(x, y, rtol=0, atol=WRAPPER_LIMIT)
    obs, info = env.reset(seed=0)
    assert list(obs) == record_keys(d, "obs_") and list(info) == record_keys(d, "info_")
    assert env.observation_space.contains(obs)
    for k, action in enumerate(d["actions"]):
        assert all(obs[key].shape == d[f"obs_{key}"][k].shape and close(obs[key], d[f"obs_{key}"][k]) for key in obs), k
        obs, reward, terminated, truncated, info = env.step(action)
        assert type(reward) is float and type(terminated) is bool and type(truncated) is bool
        assert abs(reward - d["rewards"][k]) <= WRAPPER_LIMIT
        assert terminated == d["terminated"][k] and truncated == d["truncated"][k], k
        assert all(close(info[key], d[f"info_{key}"][k + 1]) for key in info), k
    assert terminated and not truncated
    env._new_scenario = lambda: c.task.generate(1)           # a reset starts a new aircraft (decision A)
    obs, info = env.reset()
    assert obs["vz"][0] == 0.0 and info["final_altitude"] == 0.0 and info["total_reward"] == 0.0


@pytest.mark.parametrize("env", TASKS)
def test_vmap_is_the_loop_of_single_episodes(env):
    """A batch of four scenarios with other actions: the same discrete values, floats to round-off."""
    task = TASKS[env](max_steps=5)
    pool = [task.generate(s) for s in range(4)]
    actions = np.random.default_rng(0).uniform(-1, 1, (5, 4, task.n_slots, 1))
    actions[:, 1, 0] = -1.0
    reset, step = base.compiled(task)
    vreset, vstep = jax.jit(jax.vmap(task.reset)), jax.jit(jax.vmap(task.step))
    batch = base.stack(pool)
    vstate, _, _ = vreset(batch)
    singles = [reset(s)[0] for s in pool]
    for t in range(5):
        vstate, vout = vstep(vstate, batch, actions[t])
        for i, s in enumerate(pool):
            singles[i], out, _ = step(singles[i], s, actions[t, i])
            for a, b in zip(jax.tree.leaves((singles[i], out)), jax.tree.leaves((vstate, vout)), strict=True):
                a, b = np.asarray(a), np.asarray(b)[i]
                if a.dtype.kind == "f":
                    assert np.allclose(a, b, rtol=1e-9 if GPU else 1e-12, atol=backend.at_least(1e-9)), (t, i)
                else:
                    assert np.array_equal(a, b), (t, i)
    assert np.all(np.asarray(vout.truncated)[:, 0])


@pytest.mark.parametrize("env", TASKS)
def test_vector_env_runs_the_task_with_resets(env):
    """Action -1 crashes each episode. The batch then starts a new one from the pool."""
    task = TASKS[env]()
    venv = TaskVectorEnv(task, 3, n_scenarios=4, pool_seed=1)
    obs, info = venv.reset(seed=2)
    ended = np.zeros(3, int)
    for _ in range(30):
        obs, reward, terminated, truncated, info = venv.step(np.full((3, 1), -1.0))
        assert venv.observation_space.contains(obs) and np.all(np.isfinite(reward)) and not np.any(truncated)
        for i in np.flatnonzero(terminated):
            assert info["final_info"]["final_altitude"][i] == -100.0 and reward[i] <= -100.0
            assert obs["altitude"][i, 0] * 3000 + 1500 >= 1999.9 and info["final_altitude"][i] == 0.0
        ended += terminated
    assert np.all(ended >= 1)


def test_sb3_wrapper_runs_the_tasks():
    pytest.importorskip("stable_baselines3")
    from hijax_bluesky.extras.sb3_env import TaskSB3VecEnv
    for env, size in (("descent", 4), ("vertical_cr", 4 + 9 * vertical.NUM_INTRUDERS)):
        venv = TaskSB3VecEnv(TaskVectorEnv(TASKS[env](max_steps=2), 2, n_scenarios=3), flatten=True)
        assert venv.reset().shape == (2, size)
        ends = 0
        for _ in range(4):
            obs, reward, done, infos = venv.step(np.zeros((2, 1)))
            assert obs.shape == (2, size) and np.all(np.isfinite(obs))
            ends += int(done.sum())
        assert ends == 4
