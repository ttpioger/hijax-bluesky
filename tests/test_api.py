"""The BlueSky Gym interface (``hijax_bluesky.gym``, ``hijax_bluesky.zoo``) against BlueSky Gym itself.

``scripts/record_api.py`` made the same calls on BlueSky Gym and wrote ``tests/golden/api_*.npz``: the
registration, the spaces, the types of the returned values, and sequences of episodes with their
scenarios, rewards, end flags and infos. Here ``hijax_bluesky`` gets the same calls.

- Scenario of each reset: the same bits (AVX-512: ``backend.scenario_limit``), with both ways to seed.
- End flags, agents, counters: equal. Floats: ``LIMIT``, the limit of the wrapper tests (D31).
- ``known_type_differences`` and ``KEEPS_OLD_AIRCRAFT`` are the complete lists of the known differences. The
  tests fail for a difference that is not there, and for one that is there and does not exist.

Each test of this file runs with the JAX setting of a user that did nothing: float32
(``float32_program``). The classes must compute in float64 by themselves.
"""

import ast
import json
import random
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

pytest.importorskip("shapely")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import backend  # noqa: E402
import gym_cases  # noqa: E402
import gym_replay  # noqa: E402
import record_api  # noqa: E402
from test_gym_tasks import WRAPPER_LIMIT as LIMIT  # noqa: E402

import hijax_bluesky.gym as bluesky_gym  # noqa: E402
import hijax_bluesky.gym.envs  # noqa: E402
from hijax_bluesky.extras import vector_env  # noqa: E402
from hijax_bluesky.gym import vector  # noqa: E402
from hijax_bluesky.zoo import competition_v0, sector_cr_v0  # noqa: E402

bluesky_gym.register_envs()
bluesky_gym.register_envs(namespace="hijax")

CASES = tuple(record_api.CASES)
GYM_CASES = tuple(c for c in CASES if not c.startswith("zoo_"))
GYM_IDS = tuple(dict.fromkeys(record_api.CASES[c][0] for c in GYM_CASES))
ZOO = {"competition_v0": competition_v0.CompetitionZooEnv, "sector_cr_v0": sector_cr_v0.SectorCR}

# The reference environment does not remove its aircraft when the step limit cuts an episode (D6). The
# next episode there starts with the old aircraft; here with a new one. So the scenarios of a
# sequence are different from the first cut on.
KEEPS_OLD_AIRCRAFT = ("descent", "plan_waypoint")


@pytest.fixture(autouse=True)
def float32_program():
    with jax.enable_x64(False):
        yield
        assert not jax.config.jax_enable_x64          # no call changed the setting of the program


class Record:
    def __init__(self, case):
        self.case, self.zoo = case, case.startswith("zoo_")
        with np.load(gym_replay.GOLDEN / f"api_{case}.npz") as d:
            self.arrays = {k: d[k] for k in d.files}
        self.meta = json.loads(str(self.arrays.pop("_meta")))
        self.env_id, self.kwargs = record_api.CASES[case]
        self.sequences = list(dict.fromkeys(k.split("/")[0] for k in self.arrays))

    def episode(self, sequence, episode):
        prefix = f"{sequence}/{episode}/"
        return {k.removeprefix(prefix): v for k, v in self.arrays.items() if k.startswith(prefix)}

    def make(self, **more):
        if self.zoo:
            return ZOO[self.env_id](**self.kwargs)
        return gym.make(self.env_id, **self.kwargs, **more)


@pytest.fixture(scope="module")
def record():
    cache = {}
    return lambda case: cache.setdefault(case, None) or cache.update({case: Record(case)}) or cache[case]


def test_the_records_are_complete():
    assert {p.name for p in gym_replay.GOLDEN.glob("api_*.npz")} == {f"api_{c}.npz" for c in CASES}
    assert set(GYM_IDS) == set(bluesky_gym.ENVS) and len(GYM_IDS) == 8


# --------------------------------------------------------------------------
# registration, arguments, spaces
# --------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES)
def test_registration_arguments_and_spaces_are_those_of_bluesky_gym(record, case):
    meta = record(case).meta
    env = record(case).make()
    if case.startswith("zoo_"):
        cls = type(env)
        assert cls.__name__ == meta["class"] and env.metadata["name"] == meta["metadata_name"]
        assert env.possible_agents == meta["possible_agents"]
        observation_space, action_space = (f(env.possible_agents[0]) for f in (env.observation_space, env.action_space))
    else:
        cls = type(env.unwrapped)
        spec = gym.spec(meta["id"])
        assert spec.max_episode_steps == meta["max_episode_steps"] and env.spec.max_episode_steps == meta["made_spec_limit"]
        module, name = meta["entry_point"].split(":")
        assert name == cls.__name__ and spec.entry_point == f"{module.replace('bluesky_gym', 'hijax_bluesky.gym')}:{name}"
        assert gym.spec(f"hijax/{meta['id']}").entry_point == spec.entry_point
        assert getattr(hijax_bluesky.gym.envs, name) is cls
        observation_space, action_space = env.observation_space, env.action_space
    values = lambda signature: [(name, ast.literal_eval(default)) for name, default in signature
                                if "empty" not in default]
    mine, reference = values(record_api.signature_of(cls)), values(meta["signature"])
    assert [p for p in mine if p[0] != "mode"] == reference
    assert ("mode" in dict(mine)) == ("competition" in case)
    assert record_api.space_of(observation_space) == meta["observation_space"]
    assert record_api.space_of(action_space) == meta["action_space"]


def test_a_namespace_and_a_second_registration(recwarn):
    bluesky_gym.register_envs()
    bluesky_gym.register_envs(namespace="hijax")
    assert len(recwarn) == 0
    a, b = gym.make("MergeEnv-v0"), gym.make("hijax/MergeEnv-v0")
    assert type(a.unwrapped) is type(b.unwrapped)


# --------------------------------------------------------------------------
# the episodes
# --------------------------------------------------------------------------
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)


def scenario_differences(rec, d, env):
    """Give the largest difference per scenario array, the environment against the record."""
    base = env.unwrapped
    if "scenario" in d:                                              # the competition: the scenario object
        want, got = json.loads(str(d["scenario"])), json.loads(json.dumps(record_api.dataclasses.asdict(base.scenario)))
        if want == got:
            return {}
        flat = lambda x: [v for y in x for v in flat(y)] if isinstance(x, list) else (
            flat(list(x.values())) if isinstance(x, dict) else [x])
        numbers = lambda x: np.array([v for v in flat(x) if not isinstance(v, str)], dtype=float)
        return {"scenario": gym_replay.worst(numbers(got), numbers(want))}
    env_name = rec.case.removesuffix("_uniform")
    if rec.zoo:
        env_name = "sector_cr_ma"
    rows = {k: v[None] if k in record_api.START else v for k, v in d.items()}
    want = gym_cases.recorded_scenario(env_name, rows)[1]
    return {k: gym_replay.worst(getattr(base._arrays, k), v) for k, v in want._asdict().items()}


def fly(rec, d, env, reset):
    """Give the largest differences of one episode, after the checks of the exact values."""
    obs, info = env.reset(**reset)
    limit = backend.scenario_limit()
    assert {k: v for k, v in scenario_differences(rec, d, env).items() if v > limit} == {}
    names, out = (env.possible_agents if rec.zoo else None), {}
    stored = {int(k): row for row, k in enumerate(d["obs_rows"])}

    def check(name, value, want):
        out[name] = max(out.get(name, 0.0), gym_replay.worst(value, want))

    def compare(k, obs, info):
        for i, (o, n) in enumerate(((obs, info),) if names is None else
                                   ((obs.get(a), info.get(a)) for a in names)):
            pick = (lambda a: a) if names is None else (lambda a: a[i])
            if o is None:                                            # this agent is not in the episode
                assert all(np.all(np.isnan(pick(v[k]))) for key, v in d.items() if key.startswith("info/"))
                continue
            for key, value in n.items():
                check(f"info/{key}", value, pick(d[f"info/{key}"][k]))
            if k in stored:
                for key, value in (o.items() if isinstance(o, dict) else ((None, o),)):
                    check("obs" if key is None else f"obs/{key}", value,
                          pick(d["obs" if key is None else f"obs/{key}"][stored[k]]))

    compare(0, obs, info)
    for k, action in enumerate(d["actions"]):
        if names is None:
            obs, reward, terminated, truncated, info = env.step(action)
            assert (bool(terminated), bool(truncated)) == (d["terminated"][k], d["truncated"][k]), k
            check("reward", reward, d["rewards"][k])
        else:
            active = [a for i, a in enumerate(names) if d["agents"][k][i]]
            assert env.agents == active
            obs, reward, terminated, truncated, info = env.step({a: action[i] for i, a in enumerate(names) if a in active})
            assert list(obs) == active
            for a in active:
                i = names.index(a)
                assert (terminated[a], truncated[a]) == (d["terminated"][k, i], d["truncated"][k, i]), (k, a)
                check("reward", reward[a], d["rewards"][k, i])
        compare(k + 1, obs, info)
    if names is not None:
        assert env.agents == [a for i, a in enumerate(names) if d["agents"][-1][i]]
    return out


def over(out):
    return {k: v for k, v in out.items() if not v <= LIMIT}


@pytest.mark.parametrize("case", CASES)
def test_reset_with_a_seed_gives_the_episodes_of_bluesky_gym(record, case):
    """``reset(seed=n)``, then ``reset()``: 3 episodes, flown to their end. The global streams do not move."""
    rec, compared = record(case), 0
    assert rec.meta["rng_moved"] == 0                 # BlueSky takes no random number during a flight
    env = rec.make()
    for seed in record_api.SEEDS:
        seed_all(99)
        before = record_api.stream_checksum()
        for episode in range(record_api.EPISODES):
            d = rec.episode(f"full_{seed}", episode)
            assert over(fly(rec, d, env, {"seed": seed} if episode == 0 else {})) == {}
            compared += 1
            if case in KEEPS_OLD_AIRCRAFT and not d["terminated"][-1]:
                break
        assert record_api.stream_checksum() == before
    assert compared == len(record_api.SEEDS) * record_api.EPISODES or case in KEEPS_OLD_AIRCRAFT


@pytest.mark.parametrize("case", [c for c in CASES if "competition" not in c])
def test_the_global_seeds_give_the_scenarios_of_bluesky_gym(record, case):
    """``np.random.seed(n)`` and ``reset()``: an environment with no seed uses the global streams, as BlueSky Gym."""
    rec = record(case)
    env = rec.make() if rec.zoo else rec.make(max_episode_steps=2)
    for seed in record_api.SEEDS:
        seed_all(seed)
        for episode in range(record_api.EPISODES):
            d = rec.episode(f"global_{seed}", episode)
            if case in KEEPS_OLD_AIRCRAFT and episode > 0:
                env.reset()
                assert max(scenario_differences(rec, d, env).values()) > 1e-3      # the known difference exists
                break
            assert over(fly(rec, d, env, {})) == {}
            assert record_api.stream_checksum() == str(d["streams"])


def test_an_environment_with_a_seed_leaves_the_global_streams():
    """After ``reset(seed=n)`` the environment does not go back to the global streams."""
    env = gym.make("MergeEnv-v0")
    seed_all(1)
    env.reset()
    moved = record_api.stream_checksum()
    first = env.reset(seed=3)[0], env.reset()[0]
    assert record_api.stream_checksum() == moved
    seed_all(2)
    again = env.reset(seed=3)[0], env.reset()[0]
    for a, b in zip(first, again):
        assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(first[0]["x_r"], first[1]["x_r"])


def test_the_competition_uses_the_gymnasium_generator():
    """With no seed BlueSky Gym takes the seed of the operating system for the competition, not the global stream."""
    env = gym.make("CompetitionEnv-v0")
    seed_all(1)
    before = record_api.stream_checksum()
    a = env.reset()[0]
    seed_all(1)
    b = gym.make("CompetitionEnv-v0").reset()[0]
    assert record_api.stream_checksum() == before
    assert not np.array_equal(a["x_r"], b["x_r"])


# --------------------------------------------------------------------------
# types of the returned values
# --------------------------------------------------------------------------
# BlueSky Gym gives NumPy or Python numbers, as its formulas happen to; here each scalar is a Python
# float, int or bool. ``float64`` of NumPy is a Python float, so it is no difference for a script.
FLOAT_FOR_INT = {
    "plan_waypoint": ("reset/info/total_reward", "step/info/total_reward", "step/reward"),
    "descent": ("reset/info/total_reward", "reset/info/final_altitude"),
    "vertical_cr": ("reset/info/total_reward", "reset/info/final_altitude"),
    **{case: ("reset/info/total_reward",) for case in
       ("horizontal_cr", "sector_cr", "sector_cr_uniform", "static_obstacle", "merge", "zoo_sector_cr", "zoo_sector_cr_5")},
}
INT_OR_FLOAT = {case: ("step/reward", "step/info/final_altitude") for case in ("descent", "vertical_cr")}
BOOL_FOR_INT = ("descent", "plan_waypoint", "horizontal_cr", "vertical_cr", "static_obstacle", "merge")
FAF_REACHED = {k: (["array int64[1]"], ["array float64[1]"]) for k in ("reset/obs/faf_reached", "step/obs/faf_reached")}


def known_type_differences(case):
    """Give ``{name: (types of BlueSky Gym, types here)}``, the complete list for a case."""
    return {**{k: (["int"], ["float"]) for k in FLOAT_FOR_INT.get(case, ())},
            **{k: (["float", "int"], ["float"]) for k in INT_OR_FLOAT.get(case, ())},
            **({"step/terminated": (["int"], ["bool"])} if case in BOOL_FOR_INT else {}),
            **(FAF_REACHED if case == "merge" else {})}                       # decision D25


@pytest.mark.parametrize("case", CASES)
def test_types_are_those_of_bluesky_gym(record, case):
    rec = record(case)
    env, types = rec.make(), record_api.Types()
    agent = env.possible_agents[0] if rec.zoo else None
    pick = (lambda v: v[agent]) if rec.zoo else (lambda v: v)
    d = rec.episode(f"full_{record_api.SEEDS[0]}", 0)
    obs, info = env.reset(seed=record_api.SEEDS[0])
    types.add("reset/obs", pick(obs))
    types.add("reset/info", pick(info))
    for action in d["actions"]:
        if rec.zoo and agent not in env.agents:
            break
        values = env.step({a: action[i] for i, a in enumerate(env.possible_agents) if a in env.agents}
                          if rec.zoo else action)
        for name, value in zip(("obs", "reward", "terminated", "truncated", "info"), values):
            types.add(f"step/{name}", pick(value))
    mine = types.result()
    reference = {k: sorted({t.replace("float64", "float") if "array" not in t else t for t in v})
                 for k, v in rec.meta["types"].items()}
    assert set(mine) == set(reference)
    assert {k: (reference[k], mine[k]) for k in mine if mine[k] != reference[k]} == known_type_differences(case)


# --------------------------------------------------------------------------
# step limit
# --------------------------------------------------------------------------
INTRUDER_KEYS = ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance")


@pytest.mark.parametrize("case", ["merge", "horizontal_cr"])
@pytest.mark.parametrize("limit", record_api.LIMITS)
def test_another_step_limit_ends_at_the_decision_of_bluesky_gym(record, case, limit):
    rec = record(case)
    d = rec.episode(f"limit_{limit}", 0)
    env = gym.make(rec.env_id, max_episode_steps=limit)
    out = over(fly(rec, d, env, {"seed": 3}))
    if case == "merge":
        # Longer than any merge record of the flight tests (50 decisions). At decision 49 an intruder passes the
        # end of its route, where its heading differs by 1.9e-8 deg (the value of decision D24), and its position
        # then moves away from that of BlueSky in proportion to the distance flown. No limit exists for
        # these values after decision 50, so they are not checked: observed up to 3.6e-10 at decision 90.
        assert len(d["actions"]) in (70, 90)
        out = {k: v for k, v in out.items() if k.removeprefix("obs/") not in INTRUDER_KEYS}
    assert out == {}


def wrappers(env):
    names = []
    while env is not env.unwrapped:
        names.append(type(env).__name__)
        env = env.env
    return names


@pytest.mark.parametrize("env_id", [i for i in GYM_IDS if i != "CompetitionEnv-v0"])
def test_there_is_one_step_limit(env_id):
    """The limit is the wrapper ``TimeLimit`` only: the task and a class that is made directly have none."""
    env = gym.make(env_id)
    assert wrappers(env).count("TimeLimit") == 1 and env.unwrapped.task.max_steps is None
    assert type(env.unwrapped)().task.max_steps is None
    assert "TimeLimit" not in wrappers(gym.make(env_id, max_episode_steps=-1))


def fly_zero(env, n):
    """Fly ``n`` decisions with action 0. Give the number of the decisions that ended an episode, and the flags."""
    env.reset(seed=3)
    ends = []
    for k in range(n):
        *_, terminated, truncated, _ = env.step(np.zeros(env.action_space.shape))
        if np.any(terminated) or np.any(truncated):
            ends.append((k + 1, bool(np.any(terminated)), bool(np.any(truncated))))
            if not isinstance(env, gym.vector.VectorEnv):
                break
    return ends


@pytest.mark.parametrize("limit, want", [(None, 50), (3, 3), (70, 70), (-1, None)])
def test_make_vec_takes_the_step_limits_of_make(limit, want):
    args = {} if limit is None else {"max_episode_steps": limit}
    single = [fly_zero(gym.make("MergeEnv-v0", **args), 72)]
    venv = gym.make_vec("MergeEnv-v0", num_envs=1, n_scenarios=1, pool_seed=3, **args)
    ends = fly_zero(venv, 72)
    assert venv.task.max_steps == want
    assert ends[:1] == single[0]
    again = gym.make_vec("MergeEnv-v0", num_envs=1, n_scenarios=1, max_episode_steps=None)
    assert again.task.max_steps == 50


@pytest.mark.parametrize("env_id", ["MergeEnv-v0", "CompetitionEnv-v0"])
def test_a_wrong_step_limit_is_an_error(env_id):
    for limit in (0, -5):
        with pytest.raises(ValueError):
            gym.make(env_id, max_episode_steps=limit)
        with pytest.raises(ValueError, match="max_episode_steps"):
            gym.make_vec(env_id, num_envs=2, n_scenarios=1, max_episode_steps=limit)


def test_the_batch_of_the_competition_takes_no_step_limit():
    with pytest.raises(ValueError, match="sync"):
        gym.make_vec("CompetitionEnv-v0", num_envs=2, n_scenarios=1, max_episode_steps=50)
    assert gym.make_vec("CompetitionEnv-v0", num_envs=2, n_scenarios=1, max_episode_steps=-1).num_envs == 2


# --------------------------------------------------------------------------
# make_vec
# --------------------------------------------------------------------------
def same(a, b, limit=LIMIT):
    return gym_replay.worst(a, b) <= limit


SHORT = {"CompetitionEnv-v0": {"episode_time_limit": 40.0}}


@pytest.mark.parametrize("env_id", GYM_IDS)
def test_make_vec_flies_the_single_environment_of_each_scenario_seed(env_id):
    """Each episode of the batch is that of ``reset(seed=pool_seed + scenario_id)``, also after an auto-reset."""
    short = SHORT.get(env_id, {"max_episode_steps": 4})
    venv = gym.make_vec(env_id, num_envs=3, n_scenarios=5, pool_seed=20, **short)
    assert type(venv) is getattr(vector, env_id.removesuffix("Env-v0") + "VectorEnv")
    assert venv.metadata["autoreset_mode"] is gym.vector.AutoresetMode.SAME_STEP
    singles = [gym.make(env_id, **short) for _ in range(3)]
    assert venv.single_observation_space == singles[0].observation_space
    assert venv.single_action_space == singles[0].action_space
    obs, info = venv.reset(seed=6)
    ids, drawn, resets = venv.scenario_id, set(), 0
    for i, env in enumerate(singles):
        o, n = env.reset(seed=20 + int(ids[i]))
        assert all(same(obs[k][i], o[k]) for k in o) and all(same(info[k][i], n[k]) for k in n)
    rng = np.random.default_rng(0)
    for _ in range(10):
        drawn |= set(ids.tolist())
        actions = rng.uniform(-1, 1, venv.action_space.shape)
        obs, reward, terminated, truncated, info = venv.step(actions)
        ids = venv.scenario_id
        for i, env in enumerate(singles):
            o, r, te, tr, n = env.step(actions[i])
            assert (te, tr) == (terminated[i], truncated[i]) and same(reward[i], r)
            if te or tr:
                resets += 1
                assert all(same(info["final_obs"][i][k], o[k]) for k in o)
                assert all(same(info["final_info"][k][i], n[k]) for k in n)
                o, n = env.reset(seed=20 + int(ids[i]))
            assert all(same(obs[k][i], o[k]) for k in o) and all(same(info[k][i], n[k]) for k in n)
    assert resets >= 6 and len(drawn) >= 3


def test_make_vec_repeats_with_its_seed():
    venv = gym.make_vec("DescentEnv-v0", num_envs=16, n_scenarios=8)
    venv.reset(seed=1)
    first = venv.scenario_id.copy()
    venv.reset(seed=2)
    assert not np.array_equal(first, venv.scenario_id)
    venv.reset(seed=1)
    assert np.array_equal(first, venv.scenario_id)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_make_vec_with_single_environments(mode):
    """``vectorization_mode="sync"`` and ``"async"`` are the vector environments of BlueSky Gym."""
    venv = gym.make_vec("MergeEnv-v0", num_envs=2, vectorization_mode=mode, max_episode_steps=2,
                        **({"vector_kwargs": {"context": "spawn"}} if mode == "async" else {}))
    try:
        assert venv.metadata["autoreset_mode"] is gym.vector.AutoresetMode.NEXT_STEP
        singles = [gym.make("MergeEnv-v0", max_episode_steps=2) for _ in range(2)]
        obs, _ = venv.reset(seed=7)
        want = [env.reset(seed=7 + i)[0] for i, env in enumerate(singles)]
        for step in range(3):
            assert all(np.array_equal(obs[k][i], want[i][k]) for i in range(2) for k in want[i])
            obs, *_ = venv.step(np.full((2, 2), 0.5))
            # after the end of an episode the next step is its reset
            want = [env.step(np.full(2, 0.5))[0] if step < 2 else env.reset()[0] for env in singles]
        assert all(np.array_equal(obs[k][i], want[i][k]) for i in range(2) for k in want[i])
    finally:
        venv.close()


# --------------------------------------------------------------------------
# float64, imports, rendering
# --------------------------------------------------------------------------
def float_types(tree):
    return {str(leaf.dtype) for leaf in jax.tree.leaves(tree) if jax.numpy.issubdtype(leaf.dtype, jax.numpy.floating)}


def test_the_batch_is_float64_from_its_start():
    for env_id in ("MergeEnv-v0", "CompetitionEnv-v0"):
        venv = gym.make_vec(env_id, num_envs=2, n_scenarios=2)
        venv.reset(seed=0)
        venv.step(np.zeros(venv.action_space.shape))
        assert float_types(venv._pool) == float_types(venv._bstate.state) == {"float64"}
    # the check finds float32: the class of ``extras`` follows the setting of the program
    plain = vector_env.TaskVectorEnv(vector.MergeTask(), 2, n_scenarios=2)
    assert float_types(plain._pool) == {"float32"}


PROGRAM = """
import json, sys
import hijax_bluesky, hijax_bluesky.gym as bluesky_gym, hijax_bluesky.zoo
loaded = [m for m in ("jax", "stable_baselines3", "torch") if m in sys.modules]
import gymnasium as gym
import numpy as np
from hijax_bluesky.zoo import competition_v0, sector_cr_v0
bluesky_gym.register_envs()

def text(obs):
    return {k: np.asarray(v).ravel().tolist() for k, v in sorted(obs.items())}

def values():
    out = {}
    for env_id in ("MergeEnv-v0", "VerticalCREnv-v0", "CompetitionEnv-v0"):
        env = gym.make(env_id)
        env.reset(seed=3)
        for _ in range(5):
            obs, reward, *_ = env.step(np.full(env.action_space.shape, 0.3))
        venv = gym.make_vec(env_id, num_envs=2, n_scenarios=3)
        venv.reset(seed=3)
        for _ in range(5):
            vobs, vreward, *_ = venv.step(np.full(venv.action_space.shape, 0.3))
        out[env_id] = [text(obs), reward, text(vobs), vreward.tolist()]
    for cls in (sector_cr_v0.SectorCR, competition_v0.CompetitionZooEnv):
        env = cls()
        env.reset(seed=3)
        for _ in range(5):
            obs, reward, *_ = env.step({a: np.full(2, 0.3) for a in env.agents})
        first = env.agents[0]
        out[cls.__name__] = [text(obs[first] if isinstance(obs[first], dict) else {"obs": obs[first]}), reward[first]]
    return out

if __name__ == "__main__":
    import jax
    print(json.dumps({"loaded": loaded, "values": values(), "x64": bool(jax.config.jax_enable_x64),
                      "user": str(jax.numpy.ones(2).dtype)}))
"""


def test_a_new_program_with_no_jax_line_computes_in_float64(tmp_path):
    """The same values as a program in float64. ``import hijax_bluesky.gym`` loads no JAX and no SB3."""
    path = tmp_path / "program.py"
    path.write_text(PROGRAM)
    done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    got = json.loads(done.stdout.splitlines()[-1])
    assert got["loaded"] == [] and got["x64"] is False and got["user"] == "float32"
    scope = {"__name__": "program"}
    exec(compile(PROGRAM, str(path), "exec"), scope)
    with jax.enable_x64(True):
        assert json.loads(json.dumps(scope["values"]())) == got["values"]


SETTING_PROGRAM = """
import json, threading
import gymnasium as gym
import jax
import numpy as np
import hijax_bluesky.gym as bluesky_gym
from hijax_bluesky.zoo import sector_cr_v0

def user():
    return [bool(jax.config.jax_enable_x64), str(jax.numpy.ones(2).dtype)]

bluesky_gym.register_envs()
out = {"errors": 0, "after_error": []}
zoo = sector_cr_v0.SectorCR()
zoo.reset(seed=3)
env, venv = gym.make("MergeEnv-v0"), gym.make_vec("MergeEnv-v0", num_envs=2, n_scenarios=2)
env.reset(seed=3)
venv.reset(seed=3)
bad = [lambda: env.unwrapped.step(np.zeros(0)), lambda: venv.step(np.zeros((2, 0))),
       lambda: zoo.step({a: np.zeros(0) for a in zoo.agents})]
for call in bad:
    try:
        call()
    except Exception:
        out["errors"] += 1
    out["after_error"].append(user())

# One thread stops in the middle of ``step``. The main thread then looks at its own setting.
inside, go_on, seen = threading.Event(), threading.Event(), []
env = gym.make("MergeEnv-v0").unwrapped
env.reset(seed=3)

class Action:
    def __array__(self, dtype=None, copy=None):
        seen.append(user())
        inside.set()
        go_on.wait(60)
        seen.append(user())
        return np.zeros(2)

    def __getitem__(self, i):
        return np.asarray(self)[i]

def fly():
    seen.append(env.step(Action())[0]["x_r"].tolist())

thread = threading.Thread(target=fly)
thread.start()
out["stopped_inside"] = inside.wait(60)
out["main_during_step"] = user()
go_on.set()
thread.join()
out["main_after_step"] = user()
out["in_step"] = seen[:-1]
alone = gym.make("MergeEnv-v0").unwrapped
alone.reset(seed=3)
out["same_flight"] = alone.step(np.zeros(2))[0]["x_r"].tolist() == seen[-1]
print(json.dumps(out))
"""


def test_the_setting_of_the_program_stays_after_an_error_and_in_another_thread(tmp_path):
    """A new program, because the setting of the test process would hide a change (finding 2 of the P6 judge)."""
    path = tmp_path / "setting.py"
    path.write_text(SETTING_PROGRAM)
    done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    got = json.loads(done.stdout.splitlines()[-1])
    mine, inside = [False, "float32"], [True, "float64"]
    assert got["errors"] == 3 and got["after_error"] == [mine] * 3
    assert got["stopped_inside"] and got["main_during_step"] == got["main_after_step"] == mine
    assert len(got["in_step"]) >= 2 and all(x == inside for x in got["in_step"])
    assert got["same_flight"]


@pytest.mark.filterwarnings("ignore:.*render_mode")
def test_an_unknown_render_mode_is_a_clear_error():
    """The pictures have their own tests (``test_render.py``)."""
    for env_id in GYM_IDS:
        for make in (gym.make, lambda *args, **kwargs: gym.make_vec(*args, num_envs=2, n_scenarios=2, **kwargs)):
            with pytest.raises(ValueError, match="render_mode is 'ansi'") as error:
                make(env_id, render_mode="ansi")
            assert not isinstance(error.value, TypeError)          # D65 ended with step P7
    for cls in ZOO.values():
        with pytest.raises(ValueError, match="render_mode is 'ansi'"):
            cls(render_mode="ansi")


# --------------------------------------------------------------------------
# the checks of Gymnasium, PettingZoo and Stable-Baselines3
# --------------------------------------------------------------------------
@pytest.mark.parametrize("env_id", GYM_IDS)
@pytest.mark.filterwarnings("ignore:.*(infinity|normalized|render)")
def test_gymnasium_check_env(env_id):
    check_env(gym.make(env_id).unwrapped, skip_render_check=True)      # with the render check: test_render.py


@pytest.mark.parametrize("name", ZOO)
def test_pettingzoo_api(name):
    env = (competition_v0.parallel_env(n_agents=3, episode_time_limit=100.0) if name == "competition_v0"
           else sector_cr_v0.SectorCR(n_agents=4))
    parallel_api_test(env, num_cycles=60)


def test_the_competition_takes_a_scenario_object(record):
    """The argument ``scenario`` of BlueSky Gym, for the single environment, the batch and the multi-agent one."""
    from hijax_bluesky.scenario_gen import make_generator
    one = make_generator("competition", n_obstacles=5, n_intruders=10).generate(np.random.default_rng(4))
    want = gym.make("CompetitionEnv-v0").reset(seed=4)[0]
    got = gym.make("CompetitionEnv-v0", scenario=one).reset(seed=9)[0]
    batch = gym.make_vec("CompetitionEnv-v0", num_envs=2, scenario=one).reset(seed=9)[0]
    assert all(np.array_equal(want[k], got[k]) and same(batch[k][1], want[k]) for k in want)
    many = make_generator("competition", n_obstacles=5, n_intruders=0, n_agents=4).generate(np.random.default_rng(4))
    a, b = competition_v0.CompetitionZooEnv(scenario=many), competition_v0.CompetitionZooEnv(n_agents=4)
    a, b = a.reset()[0], b.reset(seed=4)[0]
    assert list(a) == list(b) and all(np.array_equal(a[i][k], b[i][k]) for i in a for k in a[i])


def make_merge():
    """An environment in a child process: the child registers by itself."""
    bluesky_gym.register_envs()
    return gym.make("MergeEnv-v0", max_episode_steps=3)


@pytest.mark.parametrize("kind", ["dummy", "subproc"])
@pytest.mark.filterwarnings("ignore:.*")
def test_stable_baselines3_trains_with_the_interface(tmp_path, kind):
    """The calls of ``main.py`` and ``multi_processing_example.py``: 128 steps, a test of the calls only."""
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env as sb3_check_env
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from hijax_bluesky.gym.utils import logger
    callback = logger.CSVLoggerCallback(str(tmp_path), "log.csv")
    if kind == "dummy":
        sb3_check_env(gym.make("MergeEnv-v0"))
        venv = make_vec_env("MergeEnv-v0", n_envs=2, vec_env_cls=DummyVecEnv)
    else:
        venv = make_vec_env(make_merge, n_envs=2, vec_env_cls=SubprocVecEnv, vec_env_kwargs={"start_method": "spawn"})
    try:
        model = sb3.PPO("MultiInputPolicy", venv, n_steps=64, batch_size=64, n_epochs=1, seed=3, device="cpu")
        model.learn(128, callback=callback)
        action, _ = model.predict(venv.reset(), deterministic=True)
        assert action.shape == (2, 2)
    finally:
        venv.close()
    rows = (tmp_path / "log.csv").read_text().splitlines()
    assert rows[0].startswith("timesteps,episodes,total_reward") and len(rows) >= 2
