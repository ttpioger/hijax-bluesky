"""Tests of the Stable-Baselines3 vector environments (``extras/sb3_env.py``).

- Single agent: the SB3 class against ``CompetitionVectorEnv`` (same seed, same
  actions). ``test_vector_env.py`` compares that class with the single wrappers.
- Multi agent: the SB3 class against a Python loop of single ``CompetitionZooEnv``
  wrappers. The loop applies the rules of the class: a row of zeros for an agent
  that ended, a new episode when the last agent ends.
- A short ``PPO`` run of SB3 on each class (it must run; no result is checked).

The pools have three recorded scenarios and one short scenario; the time limit is 80 s.
Measured values: see the note at ``MA_LIMIT``.
"""

import jax
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("pettingzoo")
pytest.importorskip("shapely")

from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from backend import at_least  # noqa: E402
from hijax_bluesky.extras.observations import OBS_KEYS  # noqa: E402
from hijax_bluesky.extras.sb3_env import CompetitionSB3VecEnv, CompetitionZooSB3VecEnv  # noqa: E402
from hijax_bluesky.extras.vector_env import CompetitionVectorEnv  # noqa: E402
from hijax_bluesky.extras.zoo import METRIC_KEYS, CompetitionZooEnv  # noqa: E402
from test_batch_env import (MA_NAMES, SA_NAMES, TIME_LIMIT, Loop, scenarios, share_jit,  # noqa: E402
                            track)

N_ENV = 6
N_DECISIONS = 24
SEED = 7
INFO_KEYS = ("total_reward",) + METRIC_KEYS

# Multi agent, the SB3 class against the loop of single wrappers. Measured on 2026-12-03
# (jax 0.12.1, CPU, float64): see the test output. The limit is ``MA_LIMIT`` of
# ``test_batch_env.py`` (5e-14, approved by the user 2026-12-03, same flights). The reward of
# the class is float32; the test compares it with the float32 value of the wrapper reward.
MA_LIMIT = 5e-14


@pytest.mark.parametrize("flatten", [False, True])
def test_sa_is_vector_env(golden, flatten):
    scs = scenarios(golden, SA_NAMES)
    venv = CompetitionVectorEnv(N_ENV, scenarios=scs, episode_time_limit=TIME_LIMIT)
    env = CompetitionSB3VecEnv(N_ENV, flatten=flatten, scenarios=scs, episode_time_limit=TIME_LIMIT)
    single = venv.single_observation_space

    def same(got, want, i=None):
        """got: SB3 observation (all rows or one row). want: dict of the vector environment."""
        if flatten:
            want = (np.stack([spaces.flatten(single, {k: v[j] for k, v in want.items()})
                              for j in range(N_ENV)]) if i is None else spaces.flatten(single, want))
            return np.array_equal(got, want)
        return all(np.array_equal(got[k], want[k]) for k in OBS_KEYS)

    assert env.num_envs == N_ENV and env.action_space == venv.single_action_space
    assert env.observation_space == (spaces.flatten_space(single) if flatten else single)
    env.seed(SEED)
    obs = env.reset()
    want, _ = venv.reset(seed=SEED)
    assert same(obs, want)
    rng = np.random.default_rng(11)
    n_done = 0
    for t in range(N_DECISIONS):
        actions = rng.uniform(-1, 1, (N_ENV, 2)).astype(np.float32)      # SB3 gives float32
        obs, reward, done, infos = env.step(actions)
        want, w_reward, ter, tru, w_info = venv.step(actions)
        assert same(obs, want)
        assert reward.dtype == np.float32 and np.array_equal(reward, w_reward.astype(np.float32))
        assert done.dtype == bool and np.array_equal(done, ter | tru)
        assert len(infos) == N_ENV
        for i in range(N_ENV):
            if not done[i]:
                assert infos[i] == {}
                continue
            n_done += 1
            assert infos[i]["TimeLimit.truncated"] == bool(tru[i] and not ter[i])
            assert same(infos[i]["terminal_observation"], w_info["final_obs"][i], i)
            for name in INFO_KEYS:
                assert infos[i][name] == w_info["final_info"][name][i], name
    assert n_done >= 10


def test_ma_is_loop_of_wrappers(golden):
    scs = scenarios(golden, MA_NAMES)
    n = 10
    make = share_jit(lambda sc: CompetitionZooEnv(scenario=sc, episode_time_limit=TIME_LIMIT))
    env = CompetitionZooSB3VecEnv(N_ENV, n_agents=n, scenarios=scs, episode_time_limit=TIME_LIMIT)
    loops = [Loop(k, scs, make) for k in jax.random.split(jax.random.key(SEED), N_ENV)]
    worst = {}
    count = {"resets": 0, "terminated": 0, "truncated": 0, "zero_rows": 0}

    def flat(lp, agent, o):
        return spaces.flatten(lp.env.observation_space(agent), o)

    assert env.num_envs == N_ENV * n
    template = make(scs[0])
    assert env.observation_space == spaces.flatten_space(template.observation_space("KL001"))
    env.seed(SEED)
    obs = env.reset()
    assert obs.shape == (N_ENV * n, env.observation_space.shape[0]) and obs.dtype == np.float64
    for b, lp in enumerate(loops):
        first = lp.reset()
        for j, a in enumerate(lp.env.possible_agents):
            track(worst, "obs", obs[b * n + j], flat(lp, a, first[a]))
    assert np.array_equal(env.scenario_id, [lp.sid for lp in loops])

    rng = np.random.default_rng(11)
    for t in range(N_DECISIONS):
        actions = rng.uniform(-1, 1, (N_ENV * n, 2)).astype(np.float32)
        obs, reward, done, infos = env.step(actions)
        assert reward.dtype == np.float32 and done.dtype == bool and len(infos) == N_ENV * n
        for b, lp in enumerate(loops):
            names = lp.env.possible_agents
            present = list(lp.env.agents)
            o, rew, ter, tru, inf = lp.env.step(
                {a: actions[b * n + names.index(a)].astype(np.float64) for a in present})
            over = not lp.env.agents
            if over:
                first = lp.reset()
                count["resets"] += 1
            for j, a in enumerate(names):
                i = b * n + j
                if a in present:
                    track(worst, "reward", reward[i], np.float32(rew[a]))
                    assert bool(done[i]) == (ter[a] or tru[a]), (t, b, a)
                    if done[i]:
                        assert infos[i]["TimeLimit.truncated"] == tru[a]
                        track(worst, "terminal_observation", infos[i]["terminal_observation"],
                              flat(lp, a, o[a]))
                        track(worst, "total_reward", infos[i]["total_reward"], inf[a]["total_reward"])
                        for name in METRIC_KEYS:
                            assert infos[i][name] == inf[a][name], (t, b, a, name)
                        count["terminated"] += int(ter[a])
                        count["truncated"] += int(tru[a])
                    else:
                        assert infos[i] == {}
                else:
                    assert reward[i] == 0.0 and not done[i] and infos[i] == {}, (t, b, a)
                if over:
                    track(worst, "obs", obs[i], flat(lp, a, first[a]))
                elif a in lp.env.agents:
                    track(worst, "obs", obs[i], flat(lp, a, o[a]))
                else:                              # the agent ended, its episode goes on
                    assert not obs[i].any(), (t, b, a)
                    count["zero_rows"] += 1
        assert np.array_equal(env.scenario_id, [lp.sid for lp in loops]), t
    print("sb3 ma", worst, count)
    over_limit = {k: v for k, v in worst.items() if v > at_least(MA_LIMIT)}
    assert not over_limit, over_limit
    assert count["resets"] >= 10 and count["terminated"] >= 10 and count["truncated"] >= 10, count
    assert count["zero_rows"] >= 10, count


def test_ma_dict_observation_and_errors(golden):
    scs = scenarios(golden, MA_NAMES)
    env = CompetitionZooSB3VecEnv(2, n_agents=10, flatten=False, scenarios=scs)
    flat = CompetitionZooSB3VecEnv(2, n_agents=10, scenarios=scs)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros((20, 2)))
    with pytest.raises(RuntimeError, match="reset"):
        env.scenario_id
    env.seed(1)
    flat.seed(1)
    obs, want = env.reset(), flat.reset()
    first = np.asarray(jax.random.key_data(jax.random.split(jax.random.key(1), 2)))
    assert not (first == np.asarray(jax.random.key_data(env._key))).all(axis=-1).any(), \
        "the key for the next reset is a key of this reset"
    assert all(obs[k].shape[0] == 20 for k in OBS_KEYS)
    assert np.array_equal(np.concatenate([obs[k] for k in sorted(OBS_KEYS)], axis=1), want)
    assert env.env_is_wrapped(VecMonitor) == [False] * 20 and env.get_attr("render_mode") == [None] * 20
    with pytest.raises(ValueError, match="10 agents"):
        CompetitionZooSB3VecEnv(2, n_agents=10, scenarios=scenarios(golden, SA_NAMES))
    with pytest.raises(ValueError, match="2 or more"):
        CompetitionZooSB3VecEnv(2, n_agents=1)
    with pytest.raises(NotImplementedError):
        env.env_method("reset")
    sa = CompetitionSB3VecEnv(2, scenarios=scenarios(golden, SA_NAMES))
    sa.reset()
    for one in (env, sa):                    # step_wait needs the actions of step_async, each time
        with pytest.raises(RuntimeError, match="step_async"):
            one.step_wait()
        one.step(np.zeros((one.num_envs, 2)))
        with pytest.raises(RuntimeError, match="step_async"):
            one.step_wait()


@pytest.mark.parametrize("kind", ["sa_dict", "sa_flat", "ma_flat"])
def test_ppo_runs(golden, kind):
    if kind == "ma_flat":
        env = CompetitionZooSB3VecEnv(2, n_agents=10, scenarios=scenarios(golden, MA_NAMES),
                                      episode_time_limit=TIME_LIMIT)
    else:
        env = CompetitionSB3VecEnv(4, flatten=kind == "sa_flat", scenarios=scenarios(golden, SA_NAMES),
                                   episode_time_limit=TIME_LIMIT)
    policy = "MultiInputPolicy" if kind == "sa_dict" else "MlpPolicy"
    monitor = VecMonitor(env)
    model = PPO(policy, monitor, n_steps=16, batch_size=32, n_epochs=1, device="cpu", seed=0)
    model.learn(total_timesteps=16 * env.num_envs * 2)
    assert model.num_timesteps >= 16 * env.num_envs * 2
    assert len(model.ep_info_buffer) > 0, "VecMonitor saw no finished episode"
    action, _ = model.predict(monitor.reset(), deterministic=True)
    assert action.shape == (env.num_envs, 2)
