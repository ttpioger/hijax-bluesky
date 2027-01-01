"""Gymnasium wrappers of a single-agent task. Optional (extra ``wrappers``).

- ``TaskEnv``: one episode of a task (``hijax_bluesky.tasks``) as a
  ``gymnasium.Env``. It works with each single-agent task.
- ``CompetitionEnv``: ``TaskEnv`` with the competition task and the arguments
  of ``CompetitionEnv`` of the reference repo
  (``bluesky_gym/envs/competition_env.py``): one agent, intruders on fixed
  routes, the same action space, observation keys and shapes, reward, end flags
  and info keys. With mode "competition" and the same seed, ``reset`` gives the
  same scenario as the reference environment.

Seeds of ``TaskEnv``: ``reset(seed=n)`` gives the scenario of seed ``n`` (``Task.streams``; for a
BlueSky Gym task the scenario of BlueSky after ``random.seed(n)`` and ``np.random.seed(n)``), and
the next ``reset()`` calls continue that stream. An environment that never got a seed takes the
streams of ``Task.streams(None)``: for a BlueSky Gym task the global ``random`` and ``numpy.random``,
as the reference.

Rendering: ``render_mode`` "rgb_array" or "human" (``extras/camera.py``). It does not change a flight.
Environments with equal tasks use the same compiled functions.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The wrappers always
return float64 NumPy arrays.

These wrappers are for tests and small experiments. They run one episode and
convert to Python dicts at each step. For speed use ``extras/vector_env.py``
or the batch functions.
"""

import gymnasium as gym
import numpy as np

from ..render.scene import PICTURES_PER_SECOND
from ..tasks.base import compiled
from ..tasks.competition import make_task
from .camera import RENDER_MODES, Camera
from .spaces import action_space, agent_obs, observation_space


class TaskEnv(gym.Env):
    """One episode of a single-agent task on the JAX simulator. The agent is aircraft 0.

    The info of the task gets one more key, ``total_reward``: the sum of the
    rewards of the episode.
    """

    metadata = {"render_modes": list(RENDER_MODES), "render_fps": PICTURES_PER_SECOND}

    def __init__(self, task, render_mode=None):
        if len(task.agents) != 1:
            raise ValueError(f"The task has {len(task.agents)} agents. This wrapper needs one agent.")
        self.task = task
        self.camera = Camera(task, render_mode)
        self.render_mode = render_mode
        self.observation_space = observation_space(task)
        self.action_space = action_space(task)
        self._reset_fn, self._step_fn = compiled(task)
        self._streams = task.streams()
        self._info = {}
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._streams = self.task.streams(int(seed))
        self._arrays = self._new_scenario()
        self.state, obs, info = self._reset_fn(self._arrays)
        self._total_reward = 0.0
        self._store_info(info)
        self.camera.reset(self.state, self._arrays, self._map, seed, self._agent_info())
        return self._obs_dict(obs), dict(self._info)

    def step(self, action):
        if self.state is None:
            raise RuntimeError("Call reset() before step().")
        row = np.zeros((self.task.n_slots,) + tuple(self.task.action_spec[2]))   # a new array at each call
        row[0] = action
        before = self.state
        self.state, out, _ = self._step_fn(before, self._arrays, row)
        reward = float(np.asarray(out.reward)[0])
        self._total_reward += reward
        self._store_info(out.info)
        terminated = bool(np.asarray(out.terminated)[0])
        truncated = bool(np.asarray(out.truncated)[0])
        if self.camera.active:
            self.camera.step(before, row, self.state, reward=[reward], terminated=[terminated],
                             truncated=[truncated], info=self._agent_info())
        return self._obs_dict(out.obs), reward, terminated, truncated, dict(self._info)

    def render(self):
        """Give the picture of the present state in mode "rgb_array", else None."""
        return self.camera.render(self.state)

    def close(self):
        self.camera.close()

    def _new_scenario(self):
        """Give the scenario arrays of the next episode."""
        return self.task.generate(self._streams)

    def _map(self):
        """Give what the pictures of the episode show that does not move."""
        return self.task.map(self._arrays)

    def _agent_info(self):
        return {name: [value] for name, value in self._info.items()}

    def _obs_dict(self, obs):
        return agent_obs(self.task, {name: np.asarray(obs[name]) for name in self.task.obs_spec}, 0)

    def _store_info(self, info):
        self._info = {"total_reward": float(self._total_reward)}
        for name in self.task.info_keys:
            self._info[name] = np.asarray(info[name])[0].item()     # a Python int, float or bool


class CompetitionEnv(TaskEnv):
    """Single-agent competition environment on the JAX simulator. The agent is aircraft 0."""

    def __init__(self, render_mode=None, scenario=None, n_intruders=10, n_obstacles=5,
                 mode="competition",
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
                 ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
        if action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        if scenario is not None:
            if len(scenario.agents) != 1:
                raise ValueError("The single-agent environment needs a scenario with one agent.")
            if len(scenario.intruder_routes) > n_intruders:
                raise ValueError(f"The scenario has {len(scenario.intruder_routes)} intruders. "
                                 f"The maximum is {n_intruders}.")
        task = make_task(
            "sa", 1 + n_intruders, n_obstacles, mode, d_heading=d_heading, d_speed=d_speed,
            action_frequency=action_frequency, reach_reward=reach_reward, drift_penalty=drift_penalty,
            intrusion_penalty=intrusion_penalty, restricted_area_penalty=restricted_area_penalty,
            sector_exit_penalty=sector_exit_penalty, episode_time_limit=episode_time_limit,
            intrusion_distance=intrusion_distance, distance_margin=distance_margin, ac_spd=ac_spd,
            altitude=altitude, center=center)
        if scenario is None:
            task.generator              # make it now: a wrong mode is an error here, not at reset
        super().__init__(task, render_mode)
        self.n_intruders = n_intruders
        self.n_obstacles = n_obstacles
        self.params, self.weights, self.obs_params = task.params, task.weights, task.obs_params
        self._fixed_scenario = scenario

    @property
    def metrics(self):
        """The info of the agent, ``{agent name: info}``. Empty before the first reset."""
        return {self.agent: dict(self._info)} if self.state is not None else {}

    def _new_scenario(self):
        scenario = self._fixed_scenario or self.task.generator.generate(self.np_random)
        self.scenario = scenario
        self.agent = scenario.agents[0].ac_id
        return self.task.to_arrays(scenario)

    def _map(self):
        return self.task.map(self._arrays, self.scenario.center)
