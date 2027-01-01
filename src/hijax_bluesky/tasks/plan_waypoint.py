"""The task ``PlanWaypointEnv-v0`` of BlueSky Gym: fly over five waypoints.

Mirror of ``bluesky_gym/envs/plan_waypoint_env.py`` of the reference repo. One
aircraft (A320, selected CAS 150 m/s) starts at 52 N, 4 E with heading 0. Five
waypoints are at 0 to 74 km. The action is a heading change. One decision is 10
updates of 1 s. The reward is the number of waypoints that the aircraft reached
in the decision (within 5 km at the end of the decision). The episode ends
(``terminated``) when all waypoints are reached.

Properties of the reference that the port copies:

- The altitude is 0 m. BlueSky (OpenAP) puts an aircraft at 0 m in the flight
  phase "ground": the largest speed is 89 m/s CAS and the largest acceleration
  is 2 m/s2. So the aircraft slows down from 150 m/s to 89 m/s after the start.
- The observation of a decision has the waypoint status of before the decision.
- The registered environment has a limit of 300 decisions (``max_steps``).

Different to the reference: each episode starts with a new aircraft. The
reference does not remove the aircraft when the limit of 300 decisions ends an
episode, so its next episode goes on from the old position, heading and speed.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import geo, kinematics
from ..constants import NM2KM
from . import gen, obs
from .base import Step, Task, frame_of, step_limit, trace_copies

DISTANCE_MARGIN = 5            # km
WAYPOINT_DISTANCE_MIN = 0      # km
WAYPOINT_DISTANCE_MAX = 75     # km
NUM_WAYPOINTS = 5
REACH_REWARD = 1
AC_SPD = 150                   # m/s CAS
D_HEADING = 45                 # deg
ALTITUDE = 0                   # m, the default of a new aircraft in BlueSky
START = (52.0, 4.0)            # deg, the default position of a new aircraft in BlueSky
MAX_EPISODE_STEPS = 300        # the limit of the registered environment


class Scenario(NamedTuple):
    """One episode before its start."""
    wpt_lat: np.ndarray        # [5] deg
    wpt_lon: np.ndarray        # [5] deg


class State(NamedTuple):
    ac: kinematics.Aircraft    # [1]
    steps: jnp.ndarray         # [] int, decisions of the episode
    reached: jnp.ndarray       # [5] bool
    done: jnp.ndarray          # [] bool, the episode ended


@dataclass(frozen=True)
class PlanWaypointTask(Task):
    """The task of ``PlanWaypointEnv-v0``."""

    action_frequency: int = 10             # updates per decision
    dt: float = 1.0                        # s, time of one update
    max_steps: int | None = MAX_EPISODE_STEPS     # decisions, then ``truncated``. None: no limit

    name = "plan_waypoint"
    agents = ("KL001",)
    n_slots = 1
    action_spec = (-1.0, 1.0, (1,))        # heading change
    info_keys = ("waypoints_completed",)

    @property
    def obs_spec(self):
        n = NUM_WAYPOINTS
        return {"cos_drift": (-1.0, 1.0, n), "sin_drift": (-1.0, 1.0, n),
                "waypoint_distance": (-np.inf, np.inf, n), "waypoint_status": (0.0, 1.0, n)}

    def jit_key(self):
        return (type(self), self.action_frequency, self.dt, self.max_steps)

    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        gen.new_aircraft(rs)
        lat0, lon0 = np.float64(START[0]), np.float64(START[1])
        points = []
        for _ in range(NUM_WAYPOINTS):
            wpt_dis = rs.randint(WAYPOINT_DISTANCE_MIN, WAYPOINT_DISTANCE_MAX)
            wpt_hdg = rs.randint(0, 359)
            points.append(gen.get_point_at_distance(lat0, lon0, wpt_dis, wpt_hdg))
        return self.scenario([p[0] for p in points], [p[1] for p in points])

    def scenario(self, wpt_lat, wpt_lon):
        """Give the scenario arrays."""
        return Scenario(np.asarray(wpt_lat, dtype=float), np.asarray(wpt_lon, dtype=float))

    def reset(self, scenario):
        lat = jnp.asarray(scenario.wpt_lat)[:1] * 0 + START[0]
        lon = jnp.zeros_like(lat) + START[1]
        ac = kinematics.create(lat, lon, jnp.zeros_like(lat), float(AC_SPD), float(ALTITUDE))
        state = State(ac, jnp.zeros((), jnp.int32), jnp.zeros(NUM_WAYPOINTS, bool), jnp.zeros((), bool))
        return state, self.observe(state.ac, state.reached, scenario), self.info(state)

    def command(self, ac, action):
        """Give the aircraft with the selected track of an action ``[N, 1]``."""
        a = jnp.asarray(action, ac.lat.dtype)
        return ac._replace(ap_trk=kinematics.heading_command(ac.hdg, a[:, 0], D_HEADING))

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep(ac, self.dt, float(ALTITUDE), ground=True)

    def step(self, state, scenario, action):
        ac = self.command(state.ac, action)
        for _ in range(self.action_frequency):
            ac, _ = self.fly(ac)
        observation = self.observe(ac, state.reached, scenario)      # the status of before the decision
        _, dist = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], scenario.wpt_lat, scenario.wpt_lon)
        new_reached = (dist * NM2KM < DISTANCE_MARGIN) & ~state.reached
        reached = state.reached | new_reached
        reward = (jnp.sum(new_reached) * REACH_REWARD).astype(ac.lat.dtype)
        terminated = jnp.all(reached)
        steps = state.steps + 1
        truncated = step_limit(steps, self.max_steps)
        new = State(ac, steps, reached, terminated | truncated)
        one = lambda v: jnp.reshape(v, (1,))
        return new, Step(observation, one(reward), one(terminated), one(truncated),
                         terminated | truncated, self.info(new))

    def active(self, state):
        return jnp.reshape(~state.done, (1,))

    def observe(self, ac, reached, scenario):
        out = obs.waypoint_obs(ac.lat[0], ac.lon[0], ac.hdg[0], scenario.wpt_lat, scenario.wpt_lon,
                               NUM_WAYPOINTS, float(WAYPOINT_DISTANCE_MAX), reached=reached)
        return obs.rows(out, 1)

    # ---- pictures ----
    def frame(self, state, scenario):
        return frame_of(state.ac, jnp.ones(1, bool), jnp.zeros(1, bool), state.reached)

    def trace(self, state, scenario, action):
        # ``reached`` is that of before the decision: the reference sets it after the last picture
        return trace_copies(self, state, scenario, action, self.action_frequency)

    def map(self, scenario):
        return {"waypoints": np.stack([scenario.wpt_lat, scenario.wpt_lon], axis=1)}

    def info(self, state):
        return {"waypoints_completed": jnp.reshape(jnp.sum(state.reached), (1,))}
