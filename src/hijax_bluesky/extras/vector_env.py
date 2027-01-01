"""Gymnasium vector environments of a single-agent task. Optional (extra ``wrappers``).

- ``TaskVectorEnv``: ``num_envs`` episodes of a task (``hijax_bluesky.tasks``)
  as a ``gymnasium.vector.VectorEnv``. It works with each single-agent task.
- ``CompetitionVectorEnv``: ``TaskVectorEnv`` with the competition task and the
  arguments of ``CompetitionEnv`` (``extras/gymnasium_env.py``).

The classes have the calls of ``gymnasium.vector.VectorEnv``: ``reset()`` and
``step(actions)`` with NumPy arrays. In the backend they fly all episodes as
one batch (``tasks/base.py``), in one compiled call per step. Each episode
gives the values of the single wrapper (``TaskEnv``): the same observation
keys, reward, end flags and info keys.

Use these classes when the policy is not in JAX (PyTorch, a standard RL
library). Such a policy cannot run inside the compiled JAX program, so these
classes are the practical path. Each ``step`` returns to Python and copies its
results to NumPy. When the policy is in JAX, use the batch functions in one
compiled loop: it is faster, and the flights are the same.

Differences to a vector of reference environments:

- A reset draws a scenario of a pool (made once, in ``__init__``). It does not
  make a new scenario.
- Auto-reset is in the same step (``AutoresetMode.SAME_STEP``). When an episode
  ends, ``obs`` holds the first observation of the new episode. The last
  observation and the last info of the old episode are in
  ``info["final_obs"]`` and ``info["final_info"]``.

Rendering: with ``render_mode="rgb_array"``, ``render()`` gives a tuple with one picture per episode, as the
vector environments of Gymnasium. There is no window for a batch.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The classes always return
float64 NumPy arrays.
"""

import jax
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ..render import draw
from ..render.scene import PICTURES_PER_SECOND
from ..tasks.base import Frame, compiled_batch, compiled_pictures, reset_keys
from ..tasks.competition import make_task
from .camera import check_picture, check_render_mode
from .spaces import action_space, observation_space


class TaskVectorEnv(VectorEnv):
    """``num_envs`` episodes of a single-agent task on the JAX simulator, as one batch.

    pool: the scenarios (``Task.make_pool`` or ``tasks.base.stack``). Default:
    ``n_scenarios`` scenarios of the generator of the task, seed ``pool_seed``.
    The info of the task gets one more key, ``total_reward``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": PICTURES_PER_SECOND,
                "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, task, num_envs, pool=None, n_scenarios=256, pool_seed=0, render_mode=None):
        if render_mode == "human":
            raise ValueError('render_mode is "human". A batch has no window. Use render_mode="rgb_array", or '
                             'gymnasium.make_vec(..., vectorization_mode="sync").')
        check_render_mode(task, render_mode)
        if num_envs < 1:
            raise ValueError("num_envs must be 1 or more.")
        if len(task.agents) != 1:
            raise ValueError(f"The task has {len(task.agents)} agents. This wrapper needs one agent.")
        if pool is None:
            pool = task.make_pool(n_scenarios, np.random.default_rng(pool_seed))
        self.task = task
        self.num_envs = int(num_envs)
        self.single_observation_space = observation_space(task)
        self.single_action_space = action_space(task)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self._pool = jax.tree.map(jax.numpy.asarray, pool)          # to the device, once
        self._reset_fn, self._step_fn = compiled_batch(task)
        self.render_mode = render_mode
        self._maps = {}                                             # scenario id -> ``Task.map``
        self._key = None
        self._bstate = None
        self._total_reward = np.zeros(self.num_envs)

    @property
    def scenario_id(self):
        """Index in the pool of the scenario of each episode. [num_envs] int."""
        if self._bstate is None:
            raise RuntimeError("Call reset() before scenario_id.")
        return np.asarray(self._bstate.scenario_id)

    def reset(self, *, seed=None, options=None):
        """Start all episodes. Episode ``i`` gets the key ``jax.random.split(jax.random.key(seed), num_envs)[i]``.

        seed None: the first reset takes a seed of the operating system; a later
        reset continues the random sequence.
        """
        if seed is not None:
            self._key = jax.random.key(int(seed))
        elif self._key is None:
            self._key = jax.random.key(int(np.random.SeedSequence().generate_state(1)[0]))
        keys, self._key = reset_keys(self._key, self.num_envs)
        self._bstate, (obs, info) = self._reset_fn(keys, self._pool)
        self._total_reward = np.zeros(self.num_envs)
        return self._obs(obs), self._info(info, self._total_reward)

    def step(self, actions):
        """Do one decision in each episode. actions: ``[num_envs, *shape]``."""
        if self._bstate is None:
            raise RuntimeError("Call reset() before step().")
        shape = tuple(self.task.action_spec[2])
        action = np.zeros((self.num_envs, self.task.n_slots) + shape)      # a new array at each call
        action[:, 0] = np.asarray(actions, np.float64).reshape((self.num_envs,) + shape)
        self._bstate, values, ended = self._step_fn(self._bstate, self._pool, action)
        obs, info, final_obs, final_info, reward, terminated, truncated = values[:7]
        reward = np.asarray(reward, np.float64)[:, 0]
        ended = np.asarray(ended)
        total = self._total_reward + reward
        last = self._info(final_info, total)
        terminated = np.array(np.asarray(terminated)[:, 0])
        truncated = np.array(np.asarray(truncated)[:, 0])
        self._total_reward = np.where(ended, 0.0, total)
        info = self._info(info, self._total_reward)
        if ended.any():
            final_obs = self._obs(final_obs)
            rows = np.full(self.num_envs, None, dtype=object)
            for i in np.flatnonzero(ended):
                rows[i] = {name: final_obs[name][i] for name in self.task.obs_spec}
            final_info = {}
            for name, value in last.items():
                final_info[name] = np.where(ended, value, np.zeros_like(value))
                final_info["_" + name] = ended.copy()
            info.update(final_obs=rows, _final_obs=ended.copy(), final_info=final_info,
                        _final_info=ended.copy())
        return self._obs(obs), reward, terminated, truncated, info

    def render(self):
        """Give a tuple with the picture of the present state of each episode, or None without a render mode."""
        if self.render_mode is None:
            return None
        if self._bstate is None:
            raise RuntimeError("Call reset() before render().")
        check_picture(self.task)
        ids = self.scenario_id
        frames = [np.asarray(v) for v in compiled_pictures(self.task)[2](self._bstate.state, self._pool, ids)]
        return tuple(draw.picture(self.task.name, Frame(*(v[i] for v in frames)), self._map(int(k)))
                     for i, k in enumerate(ids))

    def _map(self, k):
        if k not in self._maps:
            self._maps[k] = self._new_map(k, jax.tree.map(lambda v: np.asarray(v[k]), self._pool))
        return self._maps[k]

    def _new_map(self, k, scenario):
        """Give what the pictures of scenario ``k`` show that does not move."""
        return self.task.map(scenario)

    def _obs(self, obs):
        """``{key: [B, 1, size]}`` of the device -> ``{key: [B, size]}`` float64, in the reference order."""
        return {name: np.array(np.asarray(obs[name])[:, 0], np.float64) for name in self.task.obs_spec}

    def _info(self, info, total_reward):
        out = {"total_reward": np.array(total_reward, np.float64)}
        for name in self.task.info_keys:
            out[name] = np.array(np.asarray(info[name])[:, 0])
        return out


class CompetitionVectorEnv(TaskVectorEnv):
    """``num_envs`` single-agent competition episodes on the JAX simulator, as one batch.

    scenarios: a list of ``scenario_gen.Scenario`` (one agent each). Default:
    ``n_scenarios`` scenarios of the generator (``mode``, seed ``pool_seed``).
    The other arguments are those of ``CompetitionEnv``.
    """

    def __init__(self, num_envs, scenarios=None, n_scenarios=256, pool_seed=0, n_intruders=10,
                 n_obstacles=5, mode="competition", render_mode=None, **task_args):
        if num_envs < 1:
            raise ValueError("num_envs must be 1 or more.")
        task = make_task("sa", 1 + n_intruders, n_obstacles, mode, **task_args)
        if scenarios is None:
            rng = np.random.default_rng(pool_seed)
            scenarios = [task.generator.generate(rng) for _ in range(n_scenarios)]
        scenarios = list(scenarios)
        for i, scenario in enumerate(scenarios):
            if len(scenario.agents) != 1:
                raise ValueError(f"Scenario {i} does not have one agent.")
            if len(scenario.intruder_routes) > n_intruders:
                raise ValueError(f"Scenario {i} has {len(scenario.intruder_routes)} intruders. "
                                 f"The maximum is {n_intruders}.")
        super().__init__(task, num_envs, pool=task.pool(scenarios), render_mode=render_mode)
        self.n_intruders = n_intruders
        self.n_obstacles = n_obstacles
        self.scenarios = scenarios
        self.params, self.weights, self.obs_params = task.params, task.weights, task.obs_params

    def _new_map(self, k, scenario):
        return self.task.map(scenario, self.scenarios[k].center)
