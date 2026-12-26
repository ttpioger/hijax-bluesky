"""Gymnasium vector environment of the single-agent task. Optional (extra ``wrappers``).

``CompetitionVectorEnv`` has the calls of ``gymnasium.vector.VectorEnv``:
``reset()`` and ``step(actions)`` with NumPy arrays. In the backend it flies
all episodes as one batch (``extras/batch_env.py``), in one compiled call per
step. Each episode gives the values of the single wrapper ``CompetitionEnv``
(``extras/gymnasium_env.py``): the same observation keys, reward, end flags and
info keys.

Use this class when the policy is not in JAX (PyTorch, a standard RL library).
Such a policy cannot run inside the compiled JAX program, so this class is the
practical path. Each ``step`` returns to Python and copies its results to
NumPy. When the policy is in JAX, use ``batch_env`` in one compiled loop: it is
faster, and the flights are the same.

Differences to a vector of reference environments:

- A reset draws a scenario of a pool (made once, in ``__init__``). It does not
  make a new scenario.
- Auto-reset is in the same step (``AutoresetMode.SAME_STEP``). When an episode
  ends, ``obs`` holds the first observation of the new episode. The last
  observation and the last info of the old episode are in
  ``info["final_obs"]`` and ``info["final_info"]``.

For results equal to BlueSky to round-off, enable float64 before the first JAX
call: ``jax.config.update("jax_enable_x64", True)``. The class always returns
float64 NumPy arrays.
"""

from functools import partial

import jax
import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ..scenario_gen import make_generator
from ..types import EnvParams
from . import batch_env
from .base_reward import RewardWeights
from .observations import OBS_KEYS, ObsParams
from .zoo import METRIC_KEYS, observation_space


def _step(bstate, pool, action, params, obs_params, weights):
    """One batched decision. Give the new state and the values of the agent (aircraft 0)."""
    bstate, tr = batch_env.step(bstate, pool, action, "sa", params, obs_params, weights)
    agent = lambda tree: jax.tree.map(lambda a: a[:, 0], tree)
    return bstate, (agent(tr.obs), tr.reward[:, 0], agent(tr.final_obs), agent(tr.final.metrics),
                    agent(bstate.state.metrics), tr.done.episode)


def _reset(keys, pool, params, obs_params):
    bstate, obs = batch_env.reset(keys, pool, params, obs_params)
    agent = lambda tree: jax.tree.map(lambda a: a[:, 0], tree)
    return bstate, (agent(obs), agent(bstate.state.metrics))


class CompetitionVectorEnv(VectorEnv):
    """``num_envs`` single-agent competition episodes on the JAX simulator, as one batch.

    scenarios: a list of ``scenario_gen.Scenario`` (one agent each). Default:
    ``n_scenarios`` scenarios of the generator (``mode``, seed ``pool_seed``).
    The other arguments are those of ``CompetitionEnv``.
    """

    metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, num_envs, scenarios=None, n_scenarios=256, pool_seed=0, n_intruders=10,
                 n_obstacles=5, mode="competition",
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
                 ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
        if num_envs < 1:
            raise ValueError("num_envs must be 1 or more.")
        if action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        if scenarios is None:
            generator = make_generator(mode, n_obstacles=n_obstacles, n_intruders=n_intruders,
                                       agent_speed=ac_spd, center=center)
            rng = np.random.default_rng(pool_seed)
            scenarios = [generator.generate(rng) for _ in range(n_scenarios)]
        scenarios = list(scenarios)
        for i, scenario in enumerate(scenarios):
            if len(scenario.agents) != 1:
                raise ValueError(f"Scenario {i} does not have one agent.")
            if len(scenario.intruder_routes) > n_intruders:
                raise ValueError(f"Scenario {i} has {len(scenario.intruder_routes)} intruders. "
                                 f"The maximum is {n_intruders}.")
        self.num_envs = int(num_envs)
        self.n_intruders = n_intruders
        self.n_obstacles = n_obstacles
        self.scenarios = scenarios
        self.params = EnvParams(action_frequency=int(action_frequency), time_limit=episode_time_limit,
                                intrusion_nm=intrusion_distance, goal_km=distance_margin,
                                d_heading=d_heading, d_speed=d_speed, altitude=altitude)
        self.weights = RewardWeights(reach_reward, drift_penalty, intrusion_penalty,
                                     restricted_area_penalty, sector_exit_penalty)
        self.obs_params = ObsParams(spd_mean=ac_spd)
        self.single_observation_space = observation_space(n_intruders + 1, n_obstacles)
        self.single_action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

        pool = batch_env.make_pool(scenarios, n_aircraft=1 + n_intruders, n_obstacles=n_obstacles)
        self._pool = jax.tree.map(jax.numpy.asarray, pool)          # to the device, once
        bind = dict(params=self.params, obs_params=self.obs_params)
        self._reset_fn = jax.jit(partial(_reset, **bind))
        self._step_fn = jax.jit(partial(_step, weights=self.weights, **bind))
        self._key = None
        self._bstate = None
        self._total_reward = np.zeros(self.num_envs)

    @property
    def scenario_id(self):
        """Index in ``scenarios`` of the scenario of each episode. [num_envs] int."""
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
        keys, self._key = batch_env.reset_keys(self._key, self.num_envs)
        self._bstate, (obs, metrics) = self._reset_fn(keys, self._pool)
        self._total_reward = np.zeros(self.num_envs)
        return self._obs(obs), self._info(metrics, self._total_reward)

    def step(self, actions):
        """Do one decision in each episode. actions: [num_envs, 2] in [-1, 1]."""
        if self._bstate is None:
            raise RuntimeError("Call reset() before step().")
        action = np.zeros((self.num_envs, 1 + self.n_intruders, 2))      # a new array at each call
        action[:, 0] = np.asarray(actions, np.float64).reshape(self.num_envs, 2)
        self._bstate, (obs, reward, final_obs, final_metrics, metrics, ended) = self._step_fn(
            self._bstate, self._pool, action)
        reward = np.asarray(reward, np.float64)
        ended = np.asarray(ended)
        total = self._total_reward + reward
        last = self._info(final_metrics, total)
        terminated = last["waypoint_reached"] == 1
        truncated = last["flight_time"] >= self.params.time_limit
        self._total_reward = np.where(ended, 0.0, total)
        info = self._info(metrics, self._total_reward)
        if ended.any():
            final_obs = self._obs(final_obs)
            rows = np.full(self.num_envs, None, dtype=object)
            for i in np.flatnonzero(ended):
                rows[i] = {name: final_obs[name][i] for name in OBS_KEYS}
            final_info = {}
            for name, value in last.items():
                final_info[name] = np.where(ended, value, np.zeros_like(value))
                final_info["_" + name] = ended.copy()
            info.update(final_obs=rows, _final_obs=ended.copy(), final_info=final_info,
                        _final_info=ended.copy())
        return self._obs(obs), reward, terminated, truncated, info

    @staticmethod
    def _obs(obs):
        return {name: np.array(obs[name], np.float64) for name in OBS_KEYS}   # reference order

    @staticmethod
    def _info(metrics, total_reward):
        info = {"total_reward": np.array(total_reward, np.float64)}
        for name in METRIC_KEYS:
            info[name] = np.array(getattr(metrics, name))
        return info
