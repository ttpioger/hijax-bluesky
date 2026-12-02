"""Gymnasium wrapper of the single-agent simulator. Optional (extra ``wrappers``).

The class has the interface of ``CompetitionEnv`` of the reference repo
(``bluesky_gym/envs/competition_env.py``): one agent, intruders on fixed
routes, the same action space, observation keys and shapes, reward, end flags
and info keys. It has no rendering. With mode "competition" and the same seed,
``reset`` gives the same scenario as the reference environment.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The wrapper always
returns float64 NumPy arrays.

This wrapper is for tests and small experiments. It runs one episode and
converts to Python dicts at each step. For speed use ``batch.py``.
"""

from functools import partial

import gymnasium as gym
import jax
import numpy as np
from gymnasium import spaces

from .. import env as core
from .. import scenario_np
from ..scenario_gen import make_generator
from ..types import EnvParams
from .base_reward import RewardWeights, base_reward
from .observations import OBS_KEYS, ObsParams, observe, static_np
from .zoo import MAX_AREA_VERTICES, METRIC_KEYS, N_SECTOR_POINTS, observation_space


def decision(state, scenario, static, action, params, obs_params, weights):
    """Do one decision. Give ``state, observation, reward, done``.

    The observation is that of the last second that was flown. All real
    aircraft are in it: the reference does not remove an aircraft.
    """
    final, events, done = core.step(state, scenario, action, params)
    obs = observe(final, scenario, static, obs_params, alive=scenario.ac_mask)
    return final, obs, base_reward(final, scenario, events, weights), done


class CompetitionEnv(gym.Env):
    """Single-agent competition environment on the JAX simulator. The agent is aircraft 0."""

    metadata = {"render_modes": []}

    def __init__(self, render_mode=None, scenario=None, n_intruders=10, n_obstacles=5,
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
            if len(scenario.agents) != 1:
                raise ValueError("The single-agent environment needs a scenario with one agent.")
            if len(scenario.intruder_routes) > n_intruders:
                raise ValueError(f"The scenario has {len(scenario.intruder_routes)} intruders. "
                                 f"The maximum is {n_intruders}.")
        self.render_mode = None
        self.n_intruders = n_intruders
        self.n_obstacles = n_obstacles
        self.params = EnvParams(action_frequency=int(action_frequency), time_limit=episode_time_limit,
                                intrusion_nm=intrusion_distance, goal_km=distance_margin,
                                d_heading=d_heading, d_speed=d_speed, altitude=altitude)
        self.weights = RewardWeights(reach_reward, drift_penalty, intrusion_penalty,
                                     restricted_area_penalty, sector_exit_penalty)
        self.obs_params = ObsParams(spd_mean=ac_spd)
        self.observation_space = observation_space(n_intruders + 1, n_obstacles)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64)

        self._fixed_scenario = scenario
        self._generator = None
        if scenario is None:
            self._generator = make_generator(mode, n_obstacles=n_obstacles, n_intruders=n_intruders,
                                             agent_speed=ac_spd, center=center)
        self._decision = jax.jit(partial(decision, params=self.params, obs_params=self.obs_params,
                                         weights=self.weights))
        self._observe = jax.jit(partial(observe, params=self.obs_params))
        self.metrics = {}
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        scenario = self._fixed_scenario or self._generator.generate(self.np_random)
        self.scenario = scenario
        self.agent = scenario.agents[0].ac_id
        routes = scenario.intruder_routes
        self._arrays = scenario_np.to_arrays(
            scenario, n_aircraft=1 + self.n_intruders, n_areas=self.n_obstacles,
            n_area_vertices=max([MAX_AREA_VERTICES] + [len(o.vertices) for o in scenario.obstacles]),
            n_sector_vertices=max(scenario_np.MAX_SECTOR_VERTICES, len(scenario.sector)),
            n_route_waypoints=max([scenario_np.MAX_ROUTE_WAYPOINTS]
                                  + [len(r.waypoints) - 1 for r in routes]))
        self._static = static_np(scenario, self.n_obstacles, N_SECTOR_POINTS)
        self.state = core.reset(self._arrays, self.params)
        self._total_reward = 0.0
        obs = self._observe(self.state, self._arrays, self._static, alive=self._arrays.ac_mask)
        self._store_metrics()
        return self._obs_dict(obs), dict(self.metrics[self.agent])

    def step(self, action):
        row = np.zeros((1 + self.n_intruders, 2))        # a new array at each call
        row[0] = action
        self.state, obs, reward, done = self._decision(self.state, self._arrays, self._static, row)
        reward = float(np.asarray(reward)[0])
        self._total_reward += reward
        self._store_metrics()
        info = dict(self.metrics[self.agent])
        terminated = info["waypoint_reached"] == 1
        truncated = info["flight_time"] >= self.params.time_limit
        return self._obs_dict(obs), reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        pass

    def _obs_dict(self, obs):
        return {name: np.asarray(obs[name], np.float64)[0].copy() for name in OBS_KEYS}

    def _store_metrics(self):
        info = {"total_reward": float(self._total_reward)}
        for name in METRIC_KEYS:
            value = np.asarray(getattr(self.state.metrics, name))[0]
            info[name] = int(value) if value.dtype.kind == "i" else float(value)
        self.metrics = {self.agent: info}
