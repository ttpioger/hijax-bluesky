"""The task ``HorizontalCREnv-v0`` of BlueSky Gym: fly to a waypoint through five conflicts.

Mirror of ``bluesky_gym/envs/horizontal_cr_env.py`` of the reference repo. The
agent (A320, selected CAS 150 m/s) starts at 52 N, 4 E with heading 90. Its
waypoint is at 100 to 149 km, bearing 90. Five intruders start on a course
that brings each one near the agent (``creconfs`` of BlueSky); they fly straight.
The action is a heading change. One decision is 10 updates of 5 s. The episode
ends (``terminated``) when the agent is within 5 km of the waypoint at the end
of a decision.

Properties of the reference that the port copies:

- The altitude is 0 m, so all aircraft are in the flight phase "ground" of
  OpenAP: they slow down to 89 m/s CAS with 2 m/s2 (see ``plan_waypoint``). The
  conflict geometry is made for 150 m/s, so the real closest distances are not
  those of the scenario.
- One update is 5 s (not 5 updates of 1 s).
- The registered environment has a limit of 300 decisions (``max_steps``).

Different to the reference: ``average_drift`` is a sum divided by a count (the
reference: NumPy mean).
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import geo, kinematics
from . import gen, obs
from .base import Step, Task, frame_of, near_agent, step_limit, trace_copies

DISTANCE_MARGIN = 5            # km
REACH_REWARD = 1
DRIFT_PENALTY = -0.1
INTRUSION_PENALTY = -1
NUM_INTRUDERS = 5
INTRUSION_DISTANCE = 5         # NM
WAYPOINT_DISTANCE_MIN = 100    # km
WAYPOINT_DISTANCE_MAX = 150    # km
D_HEADING = 45                 # deg
AC_SPD = 150                   # m/s CAS
ALTITUDE = 0                   # m, the default of a new aircraft in BlueSky
START = (52.0, 4.0, 90.0)      # lat, lon, heading [deg] of the agent
MAX_EPISODE_STEPS = 300        # the limit of the registered environment


class Scenario(NamedTuple):
    """One episode before its start. Row 0 is the agent."""
    lat: np.ndarray            # [6] deg
    lon: np.ndarray            # [6] deg
    hdg: np.ndarray            # [6] deg, -180 to 180 for the intruders
    cas: np.ndarray            # [6] m/s
    wpt_lat: np.ndarray        # [1] deg
    wpt_lon: np.ndarray        # [1] deg


class State(NamedTuple):
    ac: kinematics.Aircraft    # [6]
    steps: jnp.ndarray         # [] int, decisions of the episode
    reached: jnp.ndarray       # [] bool
    total_intrusions: jnp.ndarray   # [] int
    drift_sum: jnp.ndarray     # [] rad
    drift_n: jnp.ndarray       # [] int
    done: jnp.ndarray          # [] bool


@dataclass(frozen=True)
class HorizontalCRTask(Task):
    """The task of ``HorizontalCREnv-v0``."""

    action_frequency: int = 10             # updates per decision
    dt: float = 5.0                        # s, time of one update
    max_steps: int | None = MAX_EPISODE_STEPS     # decisions, then ``truncated``. None: no limit

    name = "horizontal_cr"
    agents = ("KL001",)
    n_slots = 1 + NUM_INTRUDERS
    action_spec = (-1.0, 1.0, (1,))        # heading change
    info_keys = ("total_intrusions", "average_drift")

    @property
    def obs_spec(self):
        unit, real, n = (-1.0, 1.0), (-np.inf, np.inf), NUM_INTRUDERS
        return {"x_r": (*real, n), "y_r": (*real, n), "vx_r": (*real, n), "vy_r": (*real, n),
                "cos_track": (*unit, n), "sin_track": (*unit, n), "intruder_distance": (*real, n),
                "cos_drift": (*unit, 1), "sin_drift": (*unit, 1), "waypoint_distance": (*real, 1)}

    def jit_key(self):
        return (type(self), self.action_frequency, self.dt, self.max_steps)

    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        gen.new_aircraft(rs)
        lat0, lon0, hdg0 = np.float64(START[0]), np.float64(START[1]), START[2]
        alt = np.float64(ALTITUDE)
        gs = np.float64(gen.vcas2tas(AC_SPD, ALTITUDE))       # ground speed of the agent at its creation
        rows = [(lat0, lon0, hdg0, float(AC_SPD))]
        for _ in range(NUM_INTRUDERS):
            dpsi = rs.randint(45, 315)
            cpa = rs.randint(0, INTRUSION_DISTANCE)
            tlosh = rs.randint(100, 1000)
            rows.append(gen.creconfs(lat0, lon0, hdg0, gs, alt, dpsi, cpa, tlosh))
            gen.new_aircraft(rs)
        wpt_dis = rs.randint(WAYPOINT_DISTANCE_MIN, WAYPOINT_DISTANCE_MAX)
        wpt_lat, wpt_lon = gen.get_point_at_distance(lat0, lon0, wpt_dis, 90)
        col = lambda k: np.array([r[k] for r in rows], dtype=float)
        return Scenario(col(0), col(1), col(2), col(3), np.array([wpt_lat]), np.array([wpt_lon]))

    def reset(self, scenario):
        ac = kinematics.create(jnp.asarray(scenario.lat), scenario.lon, scenario.hdg, scenario.cas,
                               float(ALTITUDE))
        zero, count, no = jnp.zeros((), ac.lat.dtype), jnp.zeros((), jnp.int32), jnp.zeros((), bool)
        state = State(ac, count, no, count, zero, count, no)
        return state, self.observe(state, scenario), self.info(state)

    def command(self, ac, action):
        """Give the aircraft with the selected track of the agent (row 0 of ``action``, ``[N, 1]``)."""
        a = jnp.asarray(action, ac.lat.dtype)
        agent = jnp.arange(ac.lat.shape[0]) == 0
        return ac._replace(
            ap_trk=jnp.where(agent, kinematics.heading_command(ac.hdg, a[:, 0], D_HEADING), ac.ap_trk))

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep(ac, self.dt, float(ALTITUDE), ground=True)

    def step(self, state, scenario, action):
        ac = self.command(state.ac, action)
        for _ in range(self.action_frequency):
            ac, _ = self.fly(ac)
        drift_deg, dist_km = obs.drift(ac.lat[0], ac.lon[0], ac.hdg[0],
                                       scenario.wpt_lat[0], scenario.wpt_lon[0])
        reach_now = (dist_km < DISTANCE_MARGIN) & ~state.reached
        reached = state.reached | reach_now
        drift = jnp.abs(jnp.deg2rad(drift_deg))
        _, int_dis = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], ac.lat[1:], ac.lon[1:])
        intrusions = jnp.sum(int_dis < INTRUSION_DISTANCE)
        reward = reach_now * REACH_REWARD + drift * DRIFT_PENALTY + intrusions * INTRUSION_PENALTY
        steps = state.steps + 1
        truncated = step_limit(steps, self.max_steps)
        new = State(ac, steps, reached, state.total_intrusions + intrusions, state.drift_sum + drift,
                    state.drift_n + 1, reached | truncated)
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return new, Step(self.observe(new, scenario), full(reward), full(reached), full(truncated),
                         reached | truncated, self.info(new))

    def active(self, state):
        return (jnp.arange(self.n_slots) == 0) & ~state.done

    def observe(self, state, scenario):
        ac = state.ac
        out = {**obs.intruder_obs(0, ac.lat, ac.lon, ac.hdg, ac.tas, jnp.ones(self.n_slots, bool),
                                  NUM_INTRUDERS),
               **obs.waypoint_obs(ac.lat[0], ac.lon[0], ac.hdg[0], scenario.wpt_lat, scenario.wpt_lon,
                                  1, float(WAYPOINT_DISTANCE_MAX))}
        return obs.rows(out, self.n_slots)

    # ---- pictures ----
    def frame(self, state, scenario):
        real = jnp.ones(self.n_slots, bool)
        return frame_of(state.ac, real, near_agent(state.ac, INTRUSION_DISTANCE, real),
                        jnp.reshape(state.reached, (1,)))

    def trace(self, state, scenario, action):
        # ``reached`` is that of before the decision: the reference sets it after the last picture
        return trace_copies(self, state, scenario, action, self.action_frequency)

    def map(self, scenario):
        return {"waypoints": np.stack([scenario.wpt_lat, scenario.wpt_lon], axis=1)}

    def info(self, state):
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return {"total_intrusions": full(state.total_intrusions),
                "average_drift": full(state.drift_sum / state.drift_n)}
