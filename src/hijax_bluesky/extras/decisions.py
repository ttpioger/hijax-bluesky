"""One decision with observation and reward, in pure JAX. Optional.

The two functions give the results of the reference environments. They work
with ``jit`` and ``vmap``. The wrappers (``extras/zoo.py``,
``extras/gymnasium_env.py``) and the batched environment
(``extras/batch_env.py``) use them. This module needs only JAX.

Bind ``params``, ``obs_params`` and ``weights`` before ``jit``.

"Second" in this module means one simulator update (``params.dt`` seconds, default 1).
"""

import jax.numpy as jnp
from jax import lax

from .. import env as core
from .base_reward import base_reward
from .observations import observe, observe_rows

N_SECTOR_POINTS = 12       # sector boundary points in the observation of the reference
MAX_AREA_VERTICES = 16     # vertex slots per area in the wrappers


def decision_ma(state, scenario, static, action, params, obs_params, weights):
    """Do one multi-agent decision. Give ``state, observation, reward, done``.

    The observation of an aircraft that reaches its goal is that of the second
    of the capture, with the traffic of that second (as the reference).

    The function keeps the traffic of each second and computes one observation
    at the end: row ``i`` uses the traffic of the capture second of aircraft
    ``i``, or of the last second. ``decision_ma_each_second`` gives the same
    values with one observation per second (slower).
    """
    def second(s, _):
        in_traffic = s.alive
        s, _ = core.substep(s, scenario, params)
        return s, (s.ac.lat, s.ac.lon, s.ac.hdg, s.ac.tas, s.outside, in_traffic,
                   in_traffic & ~s.alive)

    start = core.apply_action(state, scenario, action, params)
    after, (lat, lon, hdg, tas, outside, in_traffic, removed) = lax.scan(
        second, start, None, length=params.action_frequency)
    was_removed = jnp.any(removed, axis=0)
    k = jnp.where(was_removed, jnp.argmax(removed, axis=0), params.action_frequency - 1)
    rows = jnp.arange(k.shape[0])
    alive = jnp.where(was_removed[:, None], in_traffic[k], after.alive[None, :])
    obs = observe_rows(lat[k], lon[k], hdg[k], tas[k], outside[k, rows], alive, scenario, static,
                       obs_params)
    final, events, done = core.end_decision(state, after, scenario, params)
    return final, obs, base_reward(final, scenario, events, weights), done


def decision_ma_each_second(state, scenario, static, action, params, obs_params, weights):
    """As ``decision_ma``, with one observation per second. Slow; kept as the check of ``decision_ma``."""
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


def decision_sa(state, scenario, static, action, params, obs_params, weights):
    """Do one single-agent decision. Give ``state, observation, reward, done``.

    The observation is that of the last second that was flown. All real
    aircraft are in it: the reference does not remove an aircraft.
    """
    final, events, done = core.step(state, scenario, action, params)
    obs = observe(final, scenario, static, obs_params, alive=scenario.ac_mask)
    return final, obs, base_reward(final, scenario, events, weights), done
