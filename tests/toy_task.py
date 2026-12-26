"""A small task for the tests of the generic wrappers. It is not an environment of BlueSky Gym.

``n_agents`` aircraft fly level at 350 m, and ``n_extra`` aircraft with no action fly with them.
The action of an agent is one number: the heading change (action times 30 degrees). One decision is
``updates`` simulator updates of ``dt`` seconds. Agent ``i`` ends (terminated) after ``stop[i]``
decisions, or (truncated) after ``max_decisions`` decisions. The reward is ``-|action|``.

The rows of the reward and of the end flags are right only for an agent that was active at the
start of the decision (the rule of ``tasks.base.Step``). For another row the task gives values
that are not zero on purpose: a wrapper that does not mask them fails its test.

Different to the competition task: the action shape, the observation keys, the info keys, the
update time and the end rule.
"""
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from hijax_bluesky import kinematics
from hijax_bluesky.tasks.base import Step, Task


class ToyScenario(NamedTuple):
    lat: np.ndarray    # [N] deg
    lon: np.ndarray    # [N] deg
    hdg: np.ndarray    # [N] deg
    stop: np.ndarray   # [N] int, the decision at which the aircraft ends


class ToyState(NamedTuple):
    ac: kinematics.Aircraft
    decisions: jnp.ndarray   # [] int
    active: jnp.ndarray      # [N] bool


@dataclass(frozen=True)
class ToyTask(Task):
    n_agents: int = 1
    n_extra: int = 1
    updates: int = 2
    dt: float = 5.0
    max_decisions: int = 6

    action_spec = (-1.0, 1.0, (1,))
    info_keys = ("decisions", "distance")

    @property
    def agents(self):
        return tuple(f"T{i}" for i in range(self.n_agents))

    @property
    def n_slots(self):
        return self.n_agents + self.n_extra

    @property
    def obs_spec(self):
        return {"position": (-np.inf, np.inf, 2), "heading": (0.0, 360.0, 1)}

    def generate(self, rng):
        n = self.n_slots
        return ToyScenario(52.0 + rng.uniform(-0.5, 0.5, n), 4.0 + rng.uniform(-0.5, 0.5, n),
                           rng.uniform(0.0, 360.0, n), rng.integers(2, 9, n).astype(np.int32))

    def _out(self, state):
        ac = state.ac
        obs = {"position": jnp.stack([ac.lat, ac.lon], axis=-1), "heading": ac.hdg[:, None]}
        info = {"decisions": jnp.broadcast_to(state.decisions, ac.lat.shape), "distance": ac.distflown}
        return obs, info

    def reset(self, scenario):
        ac = kinematics.create(scenario.lat, scenario.lon, scenario.hdg, 150.0, 350.0)
        state = ToyState(ac, jnp.zeros((), jnp.int32), jnp.arange(self.n_slots) < self.n_agents)
        return (state, *self._out(state))

    def step(self, state, scenario, action):
        ac = state.ac
        a = jnp.asarray(action, ac.lat.dtype)[:, 0]
        track = kinematics.heading_command(ac.hdg, a, 30.0)
        ac = ac._replace(ap_trk=jnp.where(state.active, track, ac.ap_trk))
        for _ in range(self.updates):
            ac, _ = kinematics.substep(ac, self.dt, 350.0)
        decisions = state.decisions + 1
        terminated = decisions >= scenario.stop                         # no mask, see the module text
        truncated = ~terminated & (decisions >= self.max_decisions)
        active = state.active & ~terminated & ~truncated
        state = ToyState(ac, decisions, active)
        obs, info = self._out(state)
        reward = -jnp.abs(a)                                            # no mask
        return state, Step(obs, reward, terminated, truncated, ~jnp.any(active), info)

    def active(self, state):
        return state.active
