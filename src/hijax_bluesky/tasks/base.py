"""The interface of a task, and many episodes of a task as one batch.

A task is one environment. It has:

- array sizes that are fixed for the task. JAX compiles a function one time for
  each array size, so each scenario of a task has the same sizes;
- a scenario generator in NumPy (``generate``). It runs outside ``jit``;
- pure JAX functions (``reset``, ``step``, ``active``). They work with ``jit``
  and ``vmap``.

Words:

- scenario: the arrays of one episode before its start, as a tuple of arrays
  (a JAX pytree). ``generate`` gives one.
- pool: scenarios with a leading axis ``P``. A reset inside ``jit`` cannot make
  a new scenario. It draws one of the pool, with the same probability for each.
- slot: one aircraft row. Each per-aircraft array has ``n_slots`` rows (``N``).
  The agents are the first ``len(agents)`` rows. The other rows are aircraft
  that take no action, or padding.

The wrappers of ``hijax_bluesky.extras`` use only this interface. This module
needs only JAX and NumPy.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import geo
from ..batch import BatchState, reset_keys, scenario_of
from ..frame import Frame

__all__ = ["BatchState", "BatchStep", "Frame", "Step", "Task", "batch_reset", "batch_step", "compiled",
           "compiled_batch", "compiled_pictures", "frame_of", "near_agent", "reset_keys", "stack", "step_limit",
           "trace_copies"]


class Step(NamedTuple):
    """Result of one decision of one episode."""
    obs: dict                 # {key: [N, size]}, the observation after the decision
    reward: jnp.ndarray       # [N]
    terminated: jnp.ndarray   # [N] bool
    truncated: jnp.ndarray    # [N] bool
    done: jnp.ndarray         # [] bool, the episode ended
    info: dict                # {key: [N]}, the values of ``Task.info_keys``

    # A row of ``reward``, ``terminated`` and ``truncated`` is valid only for an
    # agent that was active at the start of the decision.


class Task:
    """Base class of a task. A subclass gives the attributes and the methods.

    Make a subclass a frozen ``dataclass`` (or give it ``__eq__`` and
    ``__hash__``): then two environments with equal tasks use the same compiled
    functions. See ``jit_key``.
    """

    agents = ()                       # names of the agents. One name: a single-agent task
    n_slots = 0                       # N, the aircraft rows of each per-aircraft array
    obs_spec = {}                     # {key: (low, high, size)}, in the key order of the reference
    action_spec = (-1.0, 1.0, (2,))   # (low, high, shape) of the action of one agent
    info_keys = ()                    # keys of the info, in the order of the reference
    flat_obs = False                  # True: ``obs_spec`` has one key, and the wrappers give the
                                      # observation of an agent as one array, not as a dict
    name = None                       # name of the picture (``render.scene``) and of the task in a
                                      # flight file. None: the task has no picture

    def jit_key(self):
        """Give the key of the compiled functions. Tasks with equal keys share them.

        The key must hold each value that ``reset``, ``step`` and ``active`` read,
        and the number of agents. Default: the task itself. A subclass can leave
        out values that only the generator uses.
        """
        return self

    def streams(self, seed=None):
        """Give the random streams of an environment: the argument of ``generate`` for its episodes.

        The single wrappers call it for ``reset(seed=seed)``, and with None for an environment that
        never got a seed. Each ``generate`` call continues the streams. Default: a new
        ``numpy.random.Generator``, as the Gymnasium ``np_random`` of that seed.
        """
        return np.random.default_rng(seed)

    def generate(self, rng):
        """Give one scenario. NumPy, outside ``jit``. rng: what ``streams`` gives, or a ``numpy.random.Generator``."""
        raise NotImplementedError

    def make_pool(self, n_scenarios, rng):
        """Give a pool of ``n_scenarios`` scenarios of the generator."""
        return stack([self.generate(rng) for _ in range(n_scenarios)])

    def reset(self, scenario):
        """Give ``state, obs, info`` at the start of an episode. Pure JAX. Each agent is active."""
        raise NotImplementedError

    def step(self, state, scenario, action):
        """Do one decision. action: ``[N, *shape]``. Give ``state, Step``. Pure JAX."""
        raise NotImplementedError

    def active(self, state):
        """Give ``[N]`` bool: the aircraft that take an action in the next decision. Pure JAX."""
        raise NotImplementedError

    # A task with a ``name`` has these three methods and the attribute ``dt`` (s, time of one update).
    # They are for pictures and flight files only: a flight never uses them.
    def frame(self, state, scenario):
        """Give the ``Frame`` of a state. Pure JAX."""
        raise NotImplementedError

    def trace(self, state, scenario, action):
        """Give the updates inside a decision: ``frames, flown``. Pure JAX.

        frames: a ``Frame`` with a leading axis of ``U`` updates. ``flown``: ``[U]`` bool, False for the
        updates after the end of the episode. The flags ``alive`` and ``reached`` are those that
        BlueSky Gym draws in the update. The function flies with the same loop as ``step``, but it is
        another compiled function: its positions can differ from those of ``step`` by round-off.
        """
        raise NotImplementedError

    def map(self, scenario):
        """Give what the picture shows that does not move, as a dict. NumPy, outside ``jit``."""
        raise NotImplementedError


def frame_of(ac, alive, intrusion, reached=None):
    """Give the ``Frame`` of the aircraft ``ac``."""
    none = jnp.zeros(0, bool)
    return Frame(ac.lat, ac.lon, ac.hdg, ac.tas, ac.alt, alive, intrusion, none if reached is None else reached)


def near_agent(ac, limit_nm, others):
    """Give ``[N]`` bool: the aircraft of the mask ``others`` that are nearer than ``limit_nm`` to aircraft 0."""
    _, dist_nm = geo.kwikqdrdist(ac.lat[0], ac.lon[0], ac.lat, ac.lon)
    return others & (jnp.arange(ac.lat.shape[0]) != 0) & (dist_nm < limit_nm)


def trace_copies(task, state, scenario, action, updates):
    """Give ``Task.trace`` for a task whose ``step`` is ``command``, then ``updates`` copies of ``fly``."""
    ac, frames = task.command(state.ac, action), []
    for _ in range(updates):
        ac, _ = task.fly(ac)
        frames.append(task.frame(state._replace(ac=ac), scenario))
    return jax.tree.map(lambda *v: jnp.stack(v), *frames), jnp.ones(updates, bool)


def step_limit(steps, max_steps):
    """Tell if an episode reached its step limit. max_steps None: no limit."""
    return jnp.zeros_like(steps, dtype=bool) if max_steps is None else steps >= max_steps


def stack(scenarios):
    """Give a pool: the scenarios with a leading axis. Each scenario must have the same sizes."""
    scenarios = list(scenarios)
    if not scenarios:
        raise ValueError("The pool has no scenario.")
    shapes = {tuple(np.shape(leaf) for leaf in jax.tree.leaves(s)) for s in scenarios}
    if len(shapes) > 1:
        raise ValueError("The scenarios do not have the same array sizes.")
    return jax.tree.map(lambda *leaves: np.stack(leaves), *scenarios)


def _pool_size(pool):
    return jax.tree.leaves(pool)[0].shape[0]


def _reset_one(task, key, pool):
    key, sub = jax.random.split(key)
    scenario_id = jax.random.randint(sub, (), 0, _pool_size(pool))
    state, obs, info = task.reset(scenario_of(pool, scenario_id))
    return BatchState(state, scenario_id, key), obs, info


class BatchStep(NamedTuple):
    """Result of one batched decision. Each array has a leading axis ``B``."""
    final: Step   # the values of the decision, before an auto-reset
    obs: dict     # the observation for the next action. Where ``final.done`` is True:
                  # that of the new episode
    info: dict    # the info of the state for the next action


def _step_one(task, b, pool, action):
    state, out = task.step(b.state, scenario_of(pool, b.scenario_id), action)
    fresh, fresh_obs, fresh_info = _reset_one(task, b.key, pool)
    same = BatchState(state, b.scenario_id, b.key)
    pick = lambda new, old: jnp.where(out.done, new, old)
    return (jax.tree.map(pick, fresh, same),
            BatchStep(out, jax.tree.map(pick, fresh_obs, out.obs),
                      jax.tree.map(pick, fresh_info, out.info)))


def batch_reset(task, keys, pool):
    """Start ``B`` episodes. Give ``bstate, obs, info``.

    keys: ``B`` random keys (``reset_keys``). bstate: a ``BatchState``; its field
    ``scenario_id`` is the index in the pool of the scenario of each episode.
    """
    return jax.vmap(lambda key: _reset_one(task, key, pool))(keys)


def batch_step(task, bstate, pool, action):
    """Do one decision in each episode. action: ``[B, N, *shape]``. Give ``bstate, BatchStep``.

    Where ``final.done`` is True, ``bstate`` holds a new episode of a scenario
    of the pool. The function computes a reset for each episode at each call and
    keeps it only where the episode ended (a ``vmap`` has no branch).
    """
    return jax.vmap(lambda b, a: _step_one(task, b, pool, a))(bstate, action)


CACHE_SIZE = 64      # compiled function pairs that ``compiled`` and ``compiled_batch`` each keep


def _cached(make):
    """Keep the result of ``make(task)`` per ``task.jit_key()``. A key with no hash gets no cache.

    The result holds the first task of its key (and thus its generator), until
    ``CACHE_SIZE`` newer keys came.
    """
    cache = {}

    @functools.wraps(make)
    def get(task):
        key = task.jit_key()
        try:
            hash(key)
        except TypeError:
            return make(task)
        if key not in cache:
            if len(cache) >= CACHE_SIZE:
                del cache[next(iter(cache))]          # the oldest
            cache[key] = make(task)
        return cache[key]
    return get


@_cached
def compiled(task):
    """Give the compiled functions of one episode: ``reset, step``.

    ``reset(scenario)`` gives ``state, obs, info``. ``step(state, scenario,
    action)`` gives ``state, Step, active`` (``active``: ``Task.active`` of the
    new state). Tasks with equal ``jit_key()`` get the same functions, thus
    one compilation.
    """
    def step(state, scenario, action):
        state, out = task.step(state, scenario, action)
        return state, out, task.active(state)
    return jax.jit(task.reset), jax.jit(step)


@_cached
def compiled_pictures(task):
    """Give the compiled ``Task.frame``, ``Task.trace`` and ``Task.frame`` of a batch.

    The third function is ``frames(states, pool, scenario_ids)``. Only rendering and recording use
    these functions, and JAX compiles each one at its first call.
    """
    frames = jax.vmap(lambda state, pool, k: task.frame(state, scenario_of(pool, k)), in_axes=(0, None, 0))
    return jax.jit(task.frame), jax.jit(task.trace), jax.jit(frames)


@_cached
def compiled_batch(task):
    """Give the compiled functions of a batch: ``reset, step``. They return the agent rows only.

    ``reset(keys, pool)`` gives ``bstate, (obs, info)``. ``step(bstate, pool,
    action)`` gives ``bstate, values, done``, with ``values = (obs, info,
    final_obs, final_info, reward, terminated, truncated, was_active,
    now_active)``. Each array of ``obs`` ... ``now_active`` is ``[B, A, ...]``
    with ``A = len(task.agents)``. ``done`` is ``[B]``. ``was_active`` and
    ``now_active`` are ``Task.active`` before the decision and for the next one.
    """
    n = len(task.agents)
    rows = lambda tree: jax.tree.map(lambda a: a[:, :n], tree)

    def reset(keys, pool):
        bstate, obs, info = batch_reset(task, keys, pool)
        return bstate, rows((obs, info))

    def step(bstate, pool, action):
        was_active = jax.vmap(task.active)(bstate.state)
        bstate, out = batch_step(task, bstate, pool, action)
        f = out.final
        values = (out.obs, out.info, f.obs, f.info, f.reward, f.terminated, f.truncated,
                  was_active, jax.vmap(task.active)(bstate.state))
        return bstate, rows(values), f.done
    return jax.jit(reset), jax.jit(step)
