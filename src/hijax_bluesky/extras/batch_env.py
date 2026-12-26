"""Many episodes at once, with observation, reward and auto-reset. Optional.

This is ``batch.py`` plus the observation and the default reward of the
reference environments. Each function is pure JAX. A training loop can thus
run fully in one compiled function on a GPU, with no CPU / GPU transfer per
step.

- ``make_pool`` runs once, in NumPy (it needs shapely, extra ``scenario``).
- ``reset`` and ``step`` work with ``jit``. Bind ``kind``, ``params``,
  ``obs_params`` and ``weights`` with ``functools.partial`` before ``jit``.

``kind`` is "ma" (each aircraft is an agent, ``decision_ma``) or "sa" (aircraft
0 is the agent, the others are intruders on routes, ``decision_sa``).

The values are those of the single wrappers (``extras/zoo.py``,
``extras/gymnasium_env.py``); ``tests/test_batch_env.py`` compares them.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import batch, scenario_np
from ..types import Done, EnvParams, ScenarioArrays, State
from .base_reward import RewardWeights
from .decisions import MAX_AREA_VERTICES, N_SECTOR_POINTS, decision_ma, decision_sa
from .observations import ObsParams, ObsStatic, observe, static_np

DECISIONS = {"ma": decision_ma, "sa": decision_sa}


class EnvPool(NamedTuple):
    """A pool of ``P`` scenarios. Each array has a leading axis ``P``."""

    scenario: ScenarioArrays
    static: ObsStatic


class Transition(NamedTuple):
    """Result of one batched decision. Each array has a leading axis ``B``."""

    obs: dict          # {key: [B, N, slots]}, the observation for the next action.
                       # Where ``done.episode`` is True: that of the new episode (time 0)
    reward: jnp.ndarray   # [B, N]
    done: Done
    final_obs: dict    # the observation after the decision, before an auto-reset
    final: State       # the state after the decision, before an auto-reset


def make_pool(scenarios, n_aircraft=None, n_obstacles=5, n_sector_points=N_SECTOR_POINTS,
              dtype=np.float64):
    """Give the ``EnvPool`` of a list of ``scenario_gen.Scenario``. NumPy, outside ``jit``.

    n_aircraft: aircraft slots. Default: the largest scenario. The intruder
    slots of the observation are ``n_aircraft - 1``.
    n_obstacles: area slots, also in the observation. A scenario with more
    areas raises ``ValueError``.
    The other sizes are those of the wrappers, or larger if a scenario needs it.
    """
    scenarios = list(scenarios)
    if not scenarios:
        raise ValueError("There is no scenario.")
    if n_aircraft is None:
        n_aircraft = max(len(s.agents) + len(s.intruder_routes) for s in scenarios)
    routes = [r for s in scenarios for r in s.intruder_routes]
    sizes = dict(
        n_aircraft=n_aircraft, n_areas=n_obstacles,
        n_area_vertices=max([MAX_AREA_VERTICES]
                            + [len(o.vertices) for s in scenarios for o in s.obstacles]),
        n_sector_vertices=max([scenario_np.MAX_SECTOR_VERTICES]
                              + [len(s.sector) for s in scenarios]),
        n_route_waypoints=max([scenario_np.MAX_ROUTE_WAYPOINTS]
                              + [len(r.waypoints) - 1 for r in routes]) if routes else 0,
    )
    arrays = scenario_np.stack([scenario_np.to_arrays(s, dtype=dtype, **sizes) for s in scenarios])
    statics = [static_np(s, n_obstacles, n_sector_points, dtype) for s in scenarios]
    return EnvPool(arrays, jax.tree.map(lambda *x: np.stack(x), *statics))


def _reset_one(key, pool, params, obs_params):
    b = batch._reset_one(key, pool.scenario, params)
    scenario = batch.scenario_of(pool.scenario, b.scenario_id)
    static = batch.scenario_of(pool.static, b.scenario_id)
    return b, observe(b.state, scenario, static, obs_params, alive=scenario.ac_mask)


def _step_one(b, pool, action, kind, params, obs_params, weights):
    scenario = batch.scenario_of(pool.scenario, b.scenario_id)
    static = batch.scenario_of(pool.static, b.scenario_id)
    final, final_obs, reward, done = DECISIONS[kind](b.state, scenario, static, action, params,
                                                    obs_params, weights)
    fresh, fresh_obs = _reset_one(b.key, pool, params, obs_params)
    same = batch.BatchState(final, b.scenario_id, b.key)
    pick = lambda a, c: jnp.where(done.episode, a, c)
    return (jax.tree.map(pick, fresh, same),
            Transition(jax.tree.map(pick, fresh_obs, final_obs), reward, done, final_obs, final))


def reset(keys, pool, params=EnvParams(), obs_params=ObsParams()):
    """Start ``B`` episodes. Give ``bstate, obs``.

    keys: ``B`` random keys (``jax.random.split(key, B)``). bstate: a
    ``batch.BatchState``. obs: ``{key: [B, N, slots]}``.
    """
    return jax.vmap(lambda key: _reset_one(key, pool, params, obs_params))(keys)


def reset_keys(key, n):
    """Give the ``n`` keys of one reset and the key for the next reset.

    The keys are ``jax.random.split(key, n)``. The next key is element ``n`` of
    ``jax.random.split(key, n + 1)``, so it is not one of the ``n`` keys.
    Do not use ``jax.random.split(key, 1)[0]`` as the next key: in jax 0.12.1
    it is equal to ``jax.random.split(key, n)[0]``, the key of episode 0.
    """
    return jax.random.split(key, n), jax.random.split(key, n + 1)[n]


def step(bstate, pool, action, kind="ma", params=EnvParams(), obs_params=ObsParams(),
         weights=RewardWeights()):
    """Do one decision in each episode. action: [B, N, 2]. Give ``bstate, Transition``.

    - Where ``done.episode`` is True, ``bstate`` holds a new episode of a
      scenario of the pool and ``obs`` is its first observation. ``final_obs``
      and ``final`` hold the last values of the old episode.
    - The reward and the flags of an aircraft are valid only if it was an alive
      agent at the start of the decision (``bstate.state.alive`` and
      ``agent_mask`` of before the call). The observation row of another
      aircraft has no meaning.
    - The total counters of an episode are in ``final.metrics``.
    - "sa": an agent that captures its goal in the second of the time limit
      gets ``terminated`` only. The reference gives ``truncated`` too.

    The function computes a reset for each episode at each call and keeps it
    only where the episode ended (a ``vmap`` has no branch).
    """
    if kind not in DECISIONS:
        raise ValueError(f"kind is {kind!r}. It must be 'ma' or 'sa'.")
    return jax.vmap(lambda b, a: _step_one(b, pool, a, kind, params, obs_params, weights))(
        bstate, action)
