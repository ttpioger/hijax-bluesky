"""Stable-Baselines3 vector environments on the batch. Optional (extra ``sb3``).

BlueSky Gym trains with Stable-Baselines3 (SB3). SB3 has its own vector type
(``stable_baselines3.common.vec_env.VecEnv``). The classes here have that
type. In the backend each class flies all episodes as one batch, with one
compiled call per step.

- ``TaskSB3VecEnv``: a single-agent task (``hijax_bluesky.tasks``). One SB3
  environment is one episode. The values are those of ``TaskVectorEnv``
  (``extras/vector_env.py``). ``CompetitionSB3VecEnv`` is this class with the
  competition task.
- ``TaskZooSB3VecEnv``: a multi-agent task with one shared policy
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
  ``CompetitionZooSB3VecEnv`` is this class with the competition task.

All classes: ``flatten=True`` gives one vector per agent, the keys in sorted
order (as ``gymnasium.spaces.flatten`` of the ``Dict`` space, and as
``FlattenObs`` of ``train_zoo.py``; for ``MlpPolicy``). ``flatten=False`` gives
a dict (for ``MultiInputPolicy``). Rewards are float32, as SB3 wants them. The
``info`` of a step is empty, except in the step in which the agent ends: then
it holds the info of the task, ``total_reward``, ``terminal_observation`` and
``TimeLimit.truncated``.

A reset draws a scenario of a pool (made once, in ``__init__``). Enable float64
before the first JAX call for the flights of BlueSky.
"""

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from ..scenario_gen import agent_callsigns
from ..tasks.base import compiled_batch, reset_keys
from ..tasks.competition import make_task
from .spaces import action_space, observation_space
from .vector_env import CompetitionVectorEnv, TaskVectorEnv


def flatten_obs(obs, keys=None):
    """Give ``{key: [..., size]}`` as one array ``[..., D]``, the keys in sorted order.

    Sorted is the key order of a gymnasium ``Dict`` space. keys: the keys to
    use. Default: each key of ``obs``.
    """
    return np.concatenate([np.asarray(obs[name], np.float64) for name in sorted(keys or obs)], axis=-1)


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


class TaskSB3VecEnv(_BatchVecEnv):
    """The episodes of a ``TaskVectorEnv`` as an SB3 ``VecEnv``.

    venv: the ``TaskVectorEnv``. flatten: False gives a dict observation.
    """

    def __init__(self, venv, flatten=False):
        if not isinstance(venv, TaskVectorEnv):
            raise TypeError("venv must be a TaskVectorEnv.")
        self.venv = venv
        self.flatten = bool(flatten)
        space = venv.single_observation_space
        if self.flatten:
            space = spaces.flatten_space(space)
        super().__init__(venv.num_envs, space, venv.single_action_space)

    def reset(self):
        obs, _ = self.venv.reset(seed=self._take_seed())
        return self._obs(obs)

    def step_wait(self):
        obs, reward, terminated, truncated, info = self.venv.step(self._take_actions())
        done = terminated | truncated
        infos = [{} for _ in range(self.num_envs)]
        info_keys = ("total_reward",) + tuple(self.venv.task.info_keys)
        for i in np.flatnonzero(done):
            last = {name: info["final_info"][name][i].item() for name in info_keys}
            last["terminal_observation"] = self._obs(info["final_obs"][i])
            last["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            infos[i] = last
        return self._obs(obs), reward.astype(np.float32), done, infos

    def _obs(self, obs):
        return flatten_obs(obs) if self.flatten else obs


class CompetitionSB3VecEnv(TaskSB3VecEnv):
    """``num_envs`` single-agent competition episodes as an SB3 ``VecEnv``.

    The arguments are those of ``CompetitionVectorEnv``, and ``flatten``
    (default False: a dict observation).
    """

    def __init__(self, num_envs, flatten=False, **kwargs):
        super().__init__(CompetitionVectorEnv(num_envs, **kwargs), flatten)


class TaskZooSB3VecEnv(_BatchVecEnv):
    """``n_episodes`` episodes of a multi-agent task as an SB3 ``VecEnv`` with one row per agent.

    pool: the scenarios (``Task.make_pool`` or ``tasks.base.stack``). Default:
    ``n_scenarios`` scenarios of the generator of the task, seed ``pool_seed``.
    flatten default True: one vector per agent.
    """

    def __init__(self, task, n_episodes, pool=None, n_scenarios=256, pool_seed=0, flatten=True):
        if n_episodes < 1:
            raise ValueError("n_episodes must be 1 or more.")
        if len(task.agents) < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        if pool is None:
            pool = task.make_pool(n_scenarios, np.random.default_rng(pool_seed))
        self.task = task
        self.n_episodes = int(n_episodes)
        self.n_agents = len(task.agents)
        self.flatten = bool(flatten) or task.flat_obs       # a flat observation is one vector
        space = observation_space(task)
        if self.flatten:
            space = spaces.flatten_space(space)
        self._pool = jax.tree.map(jnp.asarray, pool)                 # to the device, once
        self._reset_fn, self._step_fn = compiled_batch(task)
        self._key = None
        self._bstate = None
        super().__init__(self.n_episodes * self.n_agents, space, action_space(task))
        self._total_reward = np.zeros(self.num_envs)

    @property
    def scenario_id(self):
        """Index in the pool of the scenario of each episode. [n_episodes] int."""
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
        keys, self._key = reset_keys(self._key, self.n_episodes)
        self._bstate, (obs, _) = self._reset_fn(keys, self._pool)
        self._total_reward = np.zeros(self.num_envs)
        return self._obs(self._rows(obs))

    def step_wait(self):
        shape = tuple(self.task.action_spec[2])
        action = np.zeros((self.n_episodes, self.task.n_slots) + shape)
        action[:, :self.n_agents] = self._take_actions().reshape((self.n_episodes, self.n_agents) + shape)
        if self._bstate is None:              # after the line above: no old actions stay
            raise RuntimeError("Call reset() before step().")
        self._bstate, values, ended = self._step_fn(self._bstate, self._pool, action)
        (obs, _, final_obs, final_info, reward, terminated, truncated, was_active,
         now_active) = jax.tree.map(np.asarray, values)
        # an agent that ended before this decision: observation 0, reward 0, no end flag
        obs = self._rows({k: np.where(now_active[:, :, None], v, 0.0) for k, v in obs.items()})
        reward = self._rows(np.where(was_active, reward, 0.0)).astype(np.float64)
        terminated = self._rows(was_active & terminated)
        truncated = self._rows(was_active & truncated)
        done = terminated | truncated
        total = self._total_reward + reward
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            final_obs = self._obs(self._rows(final_obs))
            final_info = self._rows({name: final_info[name] for name in self.task.info_keys})
            for i in np.flatnonzero(done):
                last = {"total_reward": float(total[i])}
                last.update({name: value[i].item() for name, value in final_info.items()})
                last["terminal_observation"] = (final_obs[i] if self.flatten
                                                else {k: v[i] for k, v in final_obs.items()})
                last["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
                infos[i] = last
        # a new episode starts with total 0 for each of its agents
        self._total_reward = np.where(np.repeat(np.asarray(ended), self.n_agents), 0.0, total)
        return self._obs(obs), reward.astype(np.float32), done, infos

    @staticmethod
    def _rows(tree):
        """[B, A, ...] -> [B * A, ...] for each array."""
        return jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)

    def _obs(self, obs):
        if self.flatten:
            return flatten_obs(obs, self.task.obs_spec)
        return {name: np.array(obs[name], np.float64) for name in self.task.obs_spec}


class CompetitionZooSB3VecEnv(TaskZooSB3VecEnv):
    """``n_episodes`` multi-agent competition episodes as an SB3 ``VecEnv`` with one row per agent.

    scenarios: a list of ``scenario_gen.Scenario`` with ``n_agents`` agents
    each and no intruder routes. Default: ``n_scenarios`` scenarios of the
    generator (``mode``, seed ``pool_seed``). The other arguments are those of
    ``CompetitionZooEnv``. ``flatten`` default True: one vector per agent.
    """

    def __init__(self, n_episodes, n_agents=10, flatten=True, scenarios=None, n_scenarios=256,
                 pool_seed=0, n_obstacles=5, mode="competition", **task_args):
        if n_episodes < 1:
            raise ValueError("n_episodes must be 1 or more.")
        if n_agents < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        task = make_task("ma", n_agents, n_obstacles, mode, agent_callsigns(n_agents), **task_args)
        if scenarios is None:
            rng = np.random.default_rng(pool_seed)
            scenarios = [task.generator.generate(rng) for _ in range(n_scenarios)]
        scenarios = list(scenarios)
        for i, scenario in enumerate(scenarios):
            if len(scenario.agents) != n_agents or scenario.intruder_routes:
                raise ValueError(f"Scenario {i} does not have {n_agents} agents and no intruder route.")
        super().__init__(task, n_episodes, pool=task.pool(scenarios), flatten=flatten)
        self.scenarios = scenarios
        self.params, self.weights, self.obs_params = task.params, task.weights, task.obs_params
