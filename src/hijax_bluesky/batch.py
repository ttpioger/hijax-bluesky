"""Many episodes at once, with auto-reset.

A batch is ``B`` independent episodes. Each episode flies one scenario of a
pool. A pool is a ``ScenarioArrays`` with a leading axis ``P`` (one entry per
scenario); ``scenario_np.stack`` makes it. The scenario generator runs in
NumPy, outside ``jit``. Thus a reset inside ``jit`` cannot make a new scenario:
it draws one of the pool, with the same probability for each.

Bind ``params`` with ``functools.partial`` before ``jit``, as for ``env.step``.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import env
from .types import EnvParams, State


class BatchState(NamedTuple):
    """State of ``B`` episodes. Each field has a leading axis ``B``."""

    state: State
    scenario_id: jnp.ndarray   # [B] int, index of the scenario in the pool
    key: jnp.ndarray           # [B] random key, for the next reset


def scenario_of(pool, scenario_id):
    """Give the scenario(s) of the pool with the given index (or indices)."""
    return jax.tree.map(lambda a: jnp.asarray(a)[scenario_id], pool)


def reset_keys(key, n):
    """Give the ``n`` keys of one reset and the key for the next reset.

    The keys are ``jax.random.split(key, n)``. The next key is element ``n`` of
    ``jax.random.split(key, n + 1)``, so it is not one of the ``n`` keys.
    Do not use ``jax.random.split(key, 1)[0]`` as the next key: in jax 0.12.1
    it is equal to ``jax.random.split(key, n)[0]``, the key of episode 0.
    """
    return jax.random.split(key, n), jax.random.split(key, n + 1)[n]


def _reset_one(key, pool, params):
    key, sub = jax.random.split(key)
    scenario_id = jax.random.randint(sub, (), 0, pool.ac_mask.shape[0])
    return BatchState(env.reset(scenario_of(pool, scenario_id), params), scenario_id, key)


def _step_one(bstate, pool, action, params):
    state, events, done = env.step(bstate.state, scenario_of(pool, bstate.scenario_id), action,
                                   params)
    fresh = _reset_one(bstate.key, pool, params)
    same = BatchState(state, bstate.scenario_id, bstate.key)
    return jax.tree.map(lambda a, b: jnp.where(done.episode, a, b), fresh, same), state, events, done


def reset(keys, pool, params=EnvParams()):
    """Start ``B`` episodes. keys: ``B`` random keys (``jax.random.split(key, B)``)."""
    return jax.vmap(lambda key: _reset_one(key, pool, params))(keys)


def step(bstate, pool, action, params=EnvParams()):
    """Do one decision in each episode. action: [B, N, 2].

    Returns ``bstate, final, events, done``.

    - ``final``: the ``State`` after the decision, before an auto-reset.
      Compute a reward or a last observation from ``final``.
    - ``events``, ``done``: as ``env.step``, with a leading axis ``B``.
    - ``bstate``: the state for the next call. Where ``done.episode`` is True,
      it is the reset state of a new scenario of the pool (time 0). Elsewhere
      ``bstate.state`` is equal to ``final``.

    The function computes a reset for each episode at each call and keeps it
    only where the episode ended (a ``vmap`` has no branch).
    """
    return jax.vmap(lambda b, a: _step_one(b, pool, a, params))(bstate, action)
