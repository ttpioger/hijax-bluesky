"""Stable-Baselines3 vector environments on the batch. Optional (extra ``sb3``).

BlueSky Gym trains with Stable-Baselines3 (SB3). SB3 has its own vector type
(``stable_baselines3.common.vec_env.VecEnv``). The two classes here have that
type. In the backend each class flies all episodes as one batch, with one
compiled call per step.

- ``CompetitionSB3VecEnv``: the single-agent task. One SB3 environment is one
  episode. The values are those of ``CompetitionVectorEnv``
  (``extras/vector_env.py``).
- ``CompetitionZooSB3VecEnv``: the multi-agent task with one shared policy
  (parameter sharing). One SB3 environment is one agent of one episode:
  ``num_envs = n_episodes * n_agents``, row ``episode * n_agents + agent``.
  This is the view of ``train_zoo.py`` of the reference repo (SuperSuit
  ``black_death_v3``, ``pettingzoo_env_to_vec_env_v1``, ``SB3VecEnvWrapper``),
  for many episodes at once:

  - An agent that ends (goal or time limit) gets ``done`` in that step, with
    its last observation in ``info["terminal_observation"]``.
  - While the other agents of its episode fly, its row is zeros: observation
    0, reward 0, ``done`` False.
  - When the last agent of the episode ends, each row of the episode gets the
    first observation of a new episode.

  This behaviour was written from the SuperSuit description in the reference
  repo. It was not compared with SuperSuit (SuperSuit is not a dependency).

Both classes: ``flatten=True`` gives one vector per agent, the keys in sorted
order (as ``gymnasium.spaces.flatten`` of the ``Dict`` space, and as
``FlattenObs`` of ``train_zoo.py``; for ``MlpPolicy``). ``flatten=False`` gives
a dict (for ``MultiInputPolicy``). Rewards are float32, as SB3 wants them. The
``info`` of a step is empty, except in the step in which the agent ends: then
it holds the counters, ``total_reward``, ``terminal_observation`` and
``TimeLimit.truncated``.

A reset draws a scenario of a pool (made once, in ``__init__``). Enable float64
before the first JAX call for the flights of BlueSky.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from ..scenario_gen import make_generator
from ..types import EnvParams
from . import batch_env
from .base_reward import RewardWeights
from .observations import OBS_KEYS, ObsParams
from .vector_env import CompetitionVectorEnv
from .zoo import METRIC_KEYS, observation_space

SORTED_KEYS = tuple(sorted(OBS_KEYS))      # the key order of a gymnasium ``Dict`` space


def flatten_obs(obs):
    """Give ``{key: [..., slots]}`` as one array ``[..., D]``, the keys in sorted order."""
    return np.concatenate([np.asarray(obs[name], np.float64) for name in SORTED_KEYS], axis=-1)


class _BatchVecEnv(VecEnv):
    """The methods of an SB3 ``VecEnv`` that do not depend on the task."""

    render_mode = None
    _actions = None

    def step_async(self, actions):
        self._actions = np.array(actions, np.float64)          # a copy

    def _take_actions(self):
        """Give the actions of ``step_async`` one time."""
        if self._actions is None:
            raise RuntimeError("Call step_async() before step_wait().")
        actions, self._actions = self._actions, None
        return actions

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("The episodes are one batch. They have no attribute each.")

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError("The episodes are one batch. They have no method each.")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def _take_seed(self):
        seed = self._seeds[0]
        self._reset_seeds()
        self._reset_options()
        return seed


class CompetitionSB3VecEnv(_BatchVecEnv):
    """``num_envs`` single-agent episodes as an SB3 ``VecEnv``.

    The arguments are those of ``CompetitionVectorEnv``, and ``flatten``
    (default False: a dict observation).
    """

    def __init__(self, num_envs, flatten=False, **kwargs):
        self.venv = CompetitionVectorEnv(num_envs, **kwargs)
        self.flatten = bool(flatten)
        space = self.venv.single_observation_space
        if self.flatten:
            space = spaces.flatten_space(space)
        super().__init__(num_envs, space, self.venv.single_action_space)

    def reset(self):
        obs, _ = self.venv.reset(seed=self._take_seed())
        return self._obs(obs)

    def step_wait(self):
        obs, reward, terminated, truncated, info = self.venv.step(self._take_actions())
        done = terminated | truncated
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            last = {name: info["final_info"][name][i].item() for name in ("total_reward",) + METRIC_KEYS}
            last["terminal_observation"] = self._obs(info["final_obs"][i])
            last["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            infos[i] = last
        return self._obs(obs), reward.astype(np.float32), done, infos

    def _obs(self, obs):
        return flatten_obs(obs) if self.flatten else obs


def _agents(tree):
    """[B, N, ...] -> [B * N, ...] for each leaf."""
    return jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)


def _zoo_reset(keys, pool, params, obs_params):
    bstate, obs = batch_env.reset(keys, pool, params, obs_params)
    return bstate, _agents(obs)


def _zoo_step(bstate, pool, action, params, obs_params, weights):
    """One batched decision. Give the new state and the values per agent row ``[B * N, ...]``."""
    was_alive = bstate.state.alive
    bstate, tr = batch_env.step(bstate, pool, action, "ma", params, obs_params, weights)
    now_alive = bstate.state.alive
    obs = {k: jnp.where(now_alive[:, :, None], v, 0.0) for k, v in tr.obs.items()}
    reward = jnp.where(was_alive, tr.reward, 0.0)
    terminated = was_alive & tr.done.terminated
    truncated = was_alive & tr.done.truncated
    out = (obs, reward, terminated, truncated, tr.final_obs, tr.final.metrics)
    return bstate, _agents(out), tr.done.episode


class CompetitionZooSB3VecEnv(_BatchVecEnv):
    """``n_episodes`` multi-agent episodes as an SB3 ``VecEnv`` with one row per agent.

    scenarios: a list of ``scenario_gen.Scenario`` with ``n_agents`` agents
    each and no intruder routes. Default: ``n_scenarios`` scenarios of the
    generator (``mode``, seed ``pool_seed``). The other arguments are those of
    ``CompetitionZooEnv``. ``flatten`` default True: one vector per agent.
    """

    def __init__(self, n_episodes, n_agents=10, flatten=True, scenarios=None, n_scenarios=256,
                 pool_seed=0, n_obstacles=5, mode="competition",
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
                 ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
        if n_episodes < 1:
            raise ValueError("n_episodes must be 1 or more.")
        if n_agents < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        if action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        if scenarios is None:
            generator = make_generator(mode, n_obstacles=n_obstacles, n_intruders=0,
                                       n_agents=n_agents, agent_speed=ac_spd, center=center)
            rng = np.random.default_rng(pool_seed)
            scenarios = [generator.generate(rng) for _ in range(n_scenarios)]
        scenarios = list(scenarios)
        for i, scenario in enumerate(scenarios):
            if len(scenario.agents) != n_agents or scenario.intruder_routes:
                raise ValueError(f"Scenario {i} does not have {n_agents} agents and no intruder route.")
        self.n_episodes = int(n_episodes)
        self.n_agents = int(n_agents)
        self.flatten = bool(flatten)
        self.scenarios = scenarios
        self.params = EnvParams(action_frequency=int(action_frequency), time_limit=episode_time_limit,
                                intrusion_nm=intrusion_distance, goal_km=distance_margin,
                                d_heading=d_heading, d_speed=d_speed, altitude=altitude)
        self.weights = RewardWeights(reach_reward, drift_penalty, intrusion_penalty,
                                     restricted_area_penalty, sector_exit_penalty)
        self.obs_params = ObsParams(spd_mean=ac_spd)
        space = observation_space(n_agents, n_obstacles)
        if self.flatten:
            space = spaces.flatten_space(space)
        pool = batch_env.make_pool(scenarios, n_aircraft=n_agents, n_obstacles=n_obstacles)
        self._pool = jax.tree.map(jnp.asarray, pool)                 # to the device, once
        bind = dict(params=self.params, obs_params=self.obs_params)
        self._reset_fn = jax.jit(partial(_zoo_reset, **bind))
        self._step_fn = jax.jit(partial(_zoo_step, weights=self.weights, **bind))
        self._key = None
        self._bstate = None
        super().__init__(self.n_episodes * self.n_agents, space,
                         spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64))
        self._total_reward = np.zeros(self.num_envs)

    @property
    def scenario_id(self):
        """Index in ``scenarios`` of the scenario of each episode. [n_episodes] int."""
        if self._bstate is None:
            raise RuntimeError("Call reset() before scenario_id.")
        return np.asarray(self._bstate.scenario_id)

    def reset(self):
        """Start all episodes. Episode ``b`` gets the key ``jax.random.split(jax.random.key(seed), n_episodes)[b]``.

        The seed is that of ``seed(seed)``, called before. With no seed: the
        first reset takes a seed of the operating system; a later reset
        continues the random sequence.
        """
        seed = self._take_seed()
        if seed is not None:
            self._key = jax.random.key(int(seed))
        elif self._key is None:
            self._key = jax.random.key(int(np.random.SeedSequence().generate_state(1)[0]))
        keys, self._key = batch_env.reset_keys(self._key, self.n_episodes)
        self._bstate, obs = self._reset_fn(keys, self._pool)
        self._total_reward = np.zeros(self.num_envs)
        return self._obs(obs)

    def step_wait(self):
        action = self._take_actions().reshape(self.n_episodes, self.n_agents, 2)
        if self._bstate is None:              # after the line above: no old actions stay
            raise RuntimeError("Call reset() before step().")
        self._bstate, out, ended = self._step_fn(self._bstate, self._pool, action)
        obs, reward, terminated, truncated, final_obs, final_metrics = out
        reward = np.asarray(reward, np.float64)
        terminated, truncated = np.asarray(terminated), np.asarray(truncated)
        done = terminated | truncated
        total = self._total_reward + reward
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            final_obs = self._obs(final_obs)
            metrics = {name: np.asarray(getattr(final_metrics, name)) for name in METRIC_KEYS}
            for i in np.flatnonzero(done):
                last = {"total_reward": float(total[i])}
                last.update({name: value[i].item() for name, value in metrics.items()})
                last["terminal_observation"] = (final_obs[i] if self.flatten
                                                else {k: v[i] for k, v in final_obs.items()})
                last["TimeLimit.truncated"] = bool(truncated[i])
                infos[i] = last
        # a new episode starts with total 0 for each of its agents
        self._total_reward = np.where(np.repeat(np.asarray(ended), self.n_agents), 0.0, total)
        return self._obs(obs), reward.astype(np.float32), done, infos

    def _obs(self, obs):
        if self.flatten:
            return flatten_obs(obs)
        return {name: np.array(obs[name], np.float64) for name in OBS_KEYS}
