"""PettingZoo wrapper of the multi-agent simulator. Optional (extra ``wrappers``).

The class has the interface of ``CompetitionZooEnv`` of the reference repo
(``bluesky_zoo/competition/competition.py``): the same agent names, action
space, observation keys and shapes, reward, end flags and info keys. It has no
rendering. With mode "competition" and the same seed, ``reset`` gives the same
scenario as the reference environment.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The wrapper always
returns float64 NumPy arrays.

This wrapper is for tests and small experiments. It runs one episode and
converts to Python dicts at each step. For speed use ``batch.py``.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from jax import lax
from pettingzoo import ParallelEnv

from .. import env as core
from .. import scenario_np
from ..scenario_gen import agent_callsigns, make_generator
from ..types import EnvParams
from .base_reward import RewardWeights, base_reward
from .observations import OBS_KEYS, ObsParams, observe, static_np

METRIC_KEYS = ("flight_time", "waypoint_reached", "intrusion_events", "intrusion_time",
               "sector_exit_events", "time_outside_sector", "restricted_area_events",
               "time_in_restricted_area")
N_SECTOR_POINTS = 12
MAX_AREA_VERTICES = 16


def observation_space(n_agents, n_obstacles):
    """Give the observation space of one agent, as the reference environment."""
    def box(low, high, n):
        return spaces.Box(low, high, shape=(n,), dtype=np.float64)

    inf = np.inf
    return spaces.Dict({
        "cos_drift": box(-1.0, 1.0, 1),
        "sin_drift": box(-1.0, 1.0, 1),
        "waypoint_distance": box(-inf, inf, 1),
        "airspeed": box(-inf, inf, 1),
        "x_r": box(-inf, inf, n_agents - 1),
        "y_r": box(-inf, inf, n_agents - 1),
        "vx_r": box(-inf, inf, n_agents - 1),
        "vy_r": box(-inf, inf, n_agents - 1),
        "cos_track": box(-1.0, 1.0, n_agents - 1),
        "sin_track": box(-1.0, 1.0, n_agents - 1),
        "intruder_distance": box(-inf, inf, n_agents - 1),
        "obstacle_distance": box(-inf, inf, n_obstacles),
        "obstacle_cos_bearing": box(-1.0, 1.0, n_obstacles),
        "obstacle_sin_bearing": box(-1.0, 1.0, n_obstacles),
        "obstacle_radius": box(0.0, inf, n_obstacles),
        "sector_point_distance": box(-inf, inf, N_SECTOR_POINTS),
        "sector_point_cos_bearing": box(-1.0, 1.0, N_SECTOR_POINTS),
        "sector_point_sin_bearing": box(-1.0, 1.0, N_SECTOR_POINTS),
        "inside_sector": box(0.0, 1.0, 1),
    })


def decision(state, scenario, static, action, params, obs_params, weights):
    """Do one decision. Give ``state, observation, reward, done``.

    The observation of an aircraft that reaches its goal is that of the second
    of the capture, with the traffic of that second (as the reference).
    """
    def second(s, _):
        in_traffic = s.alive
        s, _ = core.substep(s, scenario, params)
        return s, (observe(s, scenario, static, obs_params, alive=in_traffic), in_traffic & ~s.alive)

    start = core.apply_action(state, scenario, action, params)
    after, (obs_seconds, removed) = lax.scan(second, start, None, length=params.action_frequency)
    obs_end = observe(after, scenario, static, obs_params)
    was_removed = jnp.any(removed, axis=0)
    k = jnp.argmax(removed, axis=0)
    rows = jnp.arange(k.shape[0])
    obs = {name: jnp.where(was_removed[:, None], obs_seconds[name][k, rows], obs_end[name])
           for name in obs_end}
    final, events, done = core.end_decision(state, after, scenario, params)
    return final, obs, base_reward(final, scenario, events, weights), done


class CompetitionZooEnv(ParallelEnv):
    """Multi-agent competition environment on the JAX simulator."""

    metadata = {"name": "hijax_competition_v0", "render_modes": [], "is_parallelizable": True}

    def __init__(self, render_mode=None, scenario=None, n_agents=10, n_obstacles=5,
                 mode="competition",
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
                 ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
        if render_mode is not None:
            raise ValueError("This wrapper has no rendering.")
        if action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        if scenario is not None:
            if scenario.intruder_routes:
                raise ValueError("The multi-agent environment has no intruder routes.")
            n_agents = len(scenario.agents)
            self.possible_agents = [spec.ac_id for spec in scenario.agents]
        else:
            self.possible_agents = agent_callsigns(n_agents)
        if n_agents < 2:
            raise ValueError("The multi-agent environment needs 2 or more agents.")
        self.agents = []
        self.render_mode = None
        self.n_agents = n_agents
        self.n_obstacles = n_obstacles
        self.params = EnvParams(action_frequency=int(action_frequency), time_limit=episode_time_limit,
                                intrusion_nm=intrusion_distance, goal_km=distance_margin,
                                d_heading=d_heading, d_speed=d_speed, altitude=altitude)
        self.weights = RewardWeights(reach_reward, drift_penalty, intrusion_penalty,
                                     restricted_area_penalty, sector_exit_penalty)
        self.obs_params = ObsParams(spd_mean=ac_spd)

        space = observation_space(n_agents, n_obstacles)
        action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64)
        self.observation_spaces = {a: space for a in self.possible_agents}
        self.action_spaces = {a: action_space for a in self.possible_agents}

        self._fixed_scenario = scenario
        self._generator = None
        if scenario is None:
            self._generator = make_generator(mode, n_obstacles=n_obstacles, n_intruders=0,
                                             n_agents=n_agents, agent_speed=ac_spd, center=center)
        self._np_random = None
        self._decision = jax.jit(partial(decision, params=self.params, obs_params=self.obs_params,
                                         weights=self.weights))
        self._observe = jax.jit(partial(observe, params=self.obs_params))
        self.metrics = {}
        self.state = None

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._np_random is None:
            self._np_random, _ = seeding.np_random(seed)
        scenario = self._fixed_scenario or self._generator.generate(self._np_random)
        self.scenario = scenario
        self._arrays = scenario_np.to_arrays(
            scenario, n_aircraft=self.n_agents, n_areas=self.n_obstacles,
            n_area_vertices=max([MAX_AREA_VERTICES] + [len(o.vertices) for o in scenario.obstacles]),
            n_sector_vertices=max(scenario_np.MAX_SECTOR_VERTICES, len(scenario.sector)))
        self._static = static_np(scenario, self.n_obstacles, N_SECTOR_POINTS)
        self.state = core.reset(self._arrays, self.params)
        self.agents = list(self.possible_agents)
        self._total_reward = np.zeros(self.n_agents)
        self.sim_time = 0.0
        obs = self._observe(self.state, self._arrays, self._static)
        self._store_metrics()
        rows = range(self.n_agents)
        return self._obs_dict(obs, rows), {self.possible_agents[i]: self._info(i) for i in rows}

    def step(self, actions):
        index = {a: i for i, a in enumerate(self.possible_agents)}
        step_rows = [index[a] for a in self.agents]
        action = np.zeros((self.n_agents, 2))            # a new array at each call
        for a in self.agents:
            action[index[a]] = actions[a]
        self.state, obs, reward, done = self._decision(self.state, self._arrays, self._static, action)
        reward = np.asarray(reward, np.float64)
        terminated, truncated = np.asarray(done.terminated), np.asarray(done.truncated)
        self._total_reward[step_rows] += reward[step_rows]
        self.sim_time = float(self.state.time)
        self._store_metrics()
        names = [self.possible_agents[i] for i in step_rows]
        observations = self._obs_dict(obs, step_rows)
        rewards = {a: float(reward[i]) for a, i in zip(names, step_rows)}
        terminations = {a: bool(terminated[i]) for a, i in zip(names, step_rows)}
        truncations = {a: bool(truncated[i]) for a, i in zip(names, step_rows)}
        infos = {a: self._info(i) for a, i in zip(names, step_rows)}
        alive = np.asarray(self.state.alive)
        self.agents = [a for a in self.possible_agents if alive[index[a]]]
        return observations, rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        pass

    def _obs_dict(self, obs, rows):
        obs = {name: np.asarray(obs[name], np.float64) for name in OBS_KEYS}   # reference order
        return {self.possible_agents[i]: {name: value[i].copy() for name, value in obs.items()}
                for i in rows}

    def _store_metrics(self):
        m = {name: np.asarray(getattr(self.state.metrics, name)) for name in METRIC_KEYS}
        self.metrics = {a: self._info(i, m) for i, a in enumerate(self.possible_agents)}

    def _info(self, i, m=None):
        if m is None:
            return dict(self.metrics[self.possible_agents[i]])
        info = {"total_reward": float(self._total_reward[i])}
        for name in METRIC_KEYS:
            value = m[name][i]
            info[name] = int(value) if value.dtype.kind == "i" else float(value)
        return info
