"""PettingZoo wrappers of a multi-agent task. Optional (extra ``wrappers``).

- ``TaskParallelEnv``: one episode of a task (``hijax_bluesky.tasks``) as a
  ``pettingzoo.ParallelEnv``. It works with each multi-agent task.
- ``CompetitionZooEnv``: ``TaskParallelEnv`` with the competition task and the
  arguments of ``CompetitionZooEnv`` of the reference repo
  (``bluesky_zoo/competition/competition.py``): the same agent names, action
  space, observation keys and shapes, reward, end flags and info keys. With
  mode "competition" and the same seed, ``reset`` gives the same scenario as
  the reference environment.

Seeds of ``TaskParallelEnv``: as ``TaskEnv`` (``extras/gymnasium_env.py``).

Rendering: ``render_mode`` "rgb_array" or "human" (``extras/camera.py``). It does not change a flight.
Environments with equal tasks use the same compiled functions.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The wrappers always
return float64 NumPy arrays.

These wrappers are for tests and small experiments. They run one episode and
convert to Python dicts at each step. For speed use the batch functions.
"""

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from ..render.scene import PICTURES_PER_SECOND
from ..scenario_gen import agent_callsigns
from ..tasks.base import compiled
from ..tasks.competition import METRIC_KEYS, make_task, obs_spec
from . import spaces as task_spaces
from .camera import RENDER_MODES, Camera

__all__ = ["METRIC_KEYS", "CompetitionZooEnv", "TaskParallelEnv", "observation_space"]


def observation_space(n_agents, n_obstacles):
    """Give the observation space of one agent of the competition task, as the reference environment."""
    return spaces.Dict({key: spaces.Box(low, high, shape=(size,), dtype=np.float64)
                        for key, (low, high, size) in obs_spec(n_agents, n_obstacles).items()})


class TaskParallelEnv(ParallelEnv):
    """One episode of a multi-agent task on the JAX simulator. Agent ``i`` is aircraft ``i``.

    The info of the task gets one more key, ``total_reward``: the sum of the
    rewards of the agent in the episode.
    """

    metadata = {"name": "hijax_task_v0", "render_modes": list(RENDER_MODES), "render_fps": PICTURES_PER_SECOND,
                "is_parallelizable": True}

    def __init__(self, task, render_mode=None):
        if len(task.agents) < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        self.task = task
        self.possible_agents = list(task.agents)
        self.agents = []
        self.camera = Camera(task, render_mode)
        self.render_mode = render_mode
        space, action_space = task_spaces.observation_space(task), task_spaces.action_space(task)
        self.observation_spaces = {a: space for a in self.possible_agents}
        self.action_spaces = {a: action_space for a in self.possible_agents}
        self._np_random = None
        self._streams = task.streams()
        self._reset_fn, self._step_fn = compiled(task)
        self.metrics = {}
        self.state = None

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._np_random is None:
            self._np_random, _ = seeding.np_random(seed)
        if seed is not None:
            self._streams = self.task.streams(int(seed))
        self._arrays = self._new_scenario()
        self.state, obs, info = self._reset_fn(self._arrays)
        self.agents = list(self.possible_agents)
        self._total_reward = np.zeros(len(self.possible_agents))
        self._store_metrics(info)
        self.camera.reset(self.state, self._arrays, self._map, seed, self._agent_info())
        rows = range(len(self.possible_agents))
        return self._obs_dict(obs, rows), {self.possible_agents[i]: self._info(i) for i in rows}

    def step(self, actions):
        if self.state is None:
            raise RuntimeError("Call reset() before step().")
        index = {a: i for i, a in enumerate(self.possible_agents)}
        step_rows = [index[a] for a in self.agents]
        action = np.zeros((self.task.n_slots,) + tuple(self.task.action_spec[2]))   # a new array at each call
        for a in self.agents:
            action[index[a]] = actions[a]
        before = self.state
        self.state, out, active = self._step_fn(before, self._arrays, action)
        reward = np.asarray(out.reward, np.float64)
        terminated, truncated = np.asarray(out.terminated), np.asarray(out.truncated)
        self._total_reward[step_rows] += reward[step_rows]
        self._store_metrics(out.info)
        if self.camera.active:
            flew = np.isin(np.arange(len(index)), step_rows)       # the other agents have no reward
            self.camera.step(before, action, self.state, reward=np.where(flew, reward[:len(index)], np.nan),
                             terminated=flew & terminated[:len(index)], truncated=flew & truncated[:len(index)],
                             info=self._agent_info())

        names = [self.possible_agents[i] for i in step_rows]
        observations = self._obs_dict(out.obs, step_rows)
        rewards = {a: float(reward[i]) for a, i in zip(names, step_rows)}
        terminations = {a: bool(terminated[i]) for a, i in zip(names, step_rows)}
        truncations = {a: bool(truncated[i]) for a, i in zip(names, step_rows)}
        infos = {a: self._info(i) for a, i in zip(names, step_rows)}
        active = np.asarray(active)
        self.agents = [a for a in self.possible_agents if active[index[a]]]
        return observations, rewards, terminations, truncations, infos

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
        infos = [self.metrics[a] for a in self.possible_agents]
        return {name: [info[name] for info in infos] for name in infos[0]}

    def _obs_dict(self, obs, rows):
        obs = {name: np.asarray(obs[name]) for name in self.task.obs_spec}   # reference order
        return {self.possible_agents[i]: task_spaces.agent_obs(self.task, obs, i) for i in rows}

    def _store_metrics(self, info):
        m = {name: np.asarray(info[name]) for name in self.task.info_keys}
        self.metrics = {a: self._info(i, m) for i, a in enumerate(self.possible_agents)}

    def _info(self, i, m=None):
        if m is None:
            return dict(self.metrics[self.possible_agents[i]])
        info = {"total_reward": float(self._total_reward[i])}
        for name in self.task.info_keys:
            info[name] = m[name][i].item()                  # a Python int, float or bool
        return info


class CompetitionZooEnv(TaskParallelEnv):
    """Multi-agent competition environment on the JAX simulator."""

    metadata = {**TaskParallelEnv.metadata, "name": "hijax_competition_v0"}

    def __init__(self, render_mode=None, scenario=None, n_agents=10, n_obstacles=5,
                 mode="competition",
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
                 ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
        if action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        if scenario is not None:
            if scenario.intruder_routes:
                raise ValueError("The multi-agent environment has no intruder routes.")
            n_agents = len(scenario.agents)
            names = [spec.ac_id for spec in scenario.agents]
        else:
            names = agent_callsigns(n_agents)
        if n_agents < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        task = make_task(
            "ma", n_agents, n_obstacles, mode, names, d_heading=d_heading, d_speed=d_speed,
            action_frequency=action_frequency, reach_reward=reach_reward, drift_penalty=drift_penalty,
            intrusion_penalty=intrusion_penalty, restricted_area_penalty=restricted_area_penalty,
            sector_exit_penalty=sector_exit_penalty, episode_time_limit=episode_time_limit,
            intrusion_distance=intrusion_distance, distance_margin=distance_margin, ac_spd=ac_spd,
            altitude=altitude, center=center)
        if scenario is None:
            task.generator              # make it now: a wrong mode is an error here, not at reset
        super().__init__(task, render_mode)
        self.n_agents = n_agents
        self.n_obstacles = n_obstacles
        self.params, self.weights, self.obs_params = task.params, task.weights, task.obs_params
        self._fixed_scenario = scenario

    @property
    def sim_time(self):
        """Simulated time [s] of the episode."""
        return float(self.state.time)

    def _new_scenario(self):
        self.scenario = self._fixed_scenario or self.task.generator.generate(self._np_random)
        return self.task.to_arrays(self.scenario)

    def _map(self):
        return self.task.map(self._arrays, self.scenario.center)
