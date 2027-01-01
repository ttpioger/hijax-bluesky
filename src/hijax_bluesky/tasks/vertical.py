"""The tasks ``DescentEnv-v0`` and ``VerticalCREnv-v0`` of BlueSky Gym: descend to a runway.

Mirror of ``bluesky_gym/envs/descent_env.py`` and ``bluesky_gym/envs/vertical_cr_env.py`` of the
reference repo. The agent (A320, selected CAS 150 m/s) starts at 2,000 to 3,999 m. It must stay
near a target altitude and be low when it arrives at the runway. The action is a vertical speed
(action 1 = 12.5 m/s up). One decision is 30 updates of 1 s. The two tasks have the same flight,
reward and end rules:

- ``DescentTask``: the agent starts at the runway point with heading 0, and the runway distance is
  200 km minus the distance to that point. No intruders.
- ``VerticalCRTask``: the agent starts 200 km west of the runway point with heading 90. Five
  intruders start on courses that bring each one near the agent (``creconfs`` of BlueSky).

The episode ends (``terminated``) when, at the end of a decision, the altitude is 0 m or less
(crash) or the runway distance is 0 km or less.

Properties of the reference that the port copies:

- The runway distance is ``200 km - distance to the point (52, 4)``. In vertical_cr the agent flies
  TO that point, so the runway distance goes UP from -0.013 km to 200 km, and then down again: the
  episode ends about 200 km after the runway point. The end rule does not run on the reset state.
- An intruder starts with a vertical speed of up to about 2e-8 m/s, up or down (``creconfs`` with a
  very long vertical time). It has no effect after the first update.
- The action is not clipped (decision E of plan P5): an action of 2 asks for 25 m/s.
- The registered environments have a limit of 300 decisions (``max_steps``).

Different to the reference: ``DescentEnv`` does not remove the aircraft of the episode before. When
an episode stops before its end, the next ``reset`` of the reference keeps the old aircraft. This
port makes a new aircraft at each reset (decision A of plan P5).
"""

from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import lax

from .. import geo, kinematics
from ..constants import FT
from . import gen, obs
from .base import Step, Task, frame_of, near_agent, step_limit

RWY_LAT, RWY_LON = 52.0, 4.0        # deg
DEFAULT_RWY_DIS = 200               # km
ALT_MIN, ALT_MAX = 2000, 4000       # m, start altitude of the agent
TARGET_ALT_DIF = 500                # m
AC_SPD = 150                        # m/s CAS
ACTION_2_MS = 12.5                  # m/s, vertical speed of action 1
ACTION_FREQUENCY = 30               # updates per decision
MAX_EPISODE_STEPS = 300             # the limit of the registered environments

ALT_DIF_REWARD_SCALE = -5/3000
RWY_ALT_DIF_REWARD_SCALE = -50/3000
CRASH_PENALTY = -100                # the reward, and also ``final_altitude`` after a crash
INTRUSION_PENALTY = -50
NUM_INTRUDERS = 5
INTRUSION_DISTANCE = 5              # NM
VERTICAL_MARGIN = 1000 * FT         # m
TIME_TO_VERTICAL_CONFLICT = 100000000000.   # s, ``tlosv`` of the reference

ALT_MEAN, ALT_STD = 1500, 3000      # m
VZ_MEAN, VZ_STD = 0, 5              # m/s
RWY_DIS_MEAN, RWY_DIS_STD = 100, 200    # km


class Scenario(NamedTuple):
    """One episode before its start. Row 0 is the agent."""
    lat: np.ndarray            # [N] deg
    lon: np.ndarray            # [N] deg
    hdg: np.ndarray            # [N] deg, -180 to 180 for the intruders
    cas: np.ndarray            # [N] m/s
    alt: np.ndarray            # [N] m
    vs: np.ndarray             # [N] m/s, vertical speed and selected vertical speed at the start
    target_alt: np.ndarray     # [1] m


class State(NamedTuple):
    ac: kinematics.Aircraft         # [N]
    steps: jnp.ndarray              # [] int, decisions of the episode
    total_intrusions: jnp.ndarray   # [] int
    final_altitude: jnp.ndarray     # [] m, 0 until the episode ends by the end rule
    done: jnp.ndarray               # [] bool


def end_rule(runway_km, alt, target_alt):
    """Give ``reward, crash, landed`` of the altitude part, for the state after a decision.

    The order is that of the reference: an aircraft at 0 m or less is a crash, also after the runway.
    """
    flying = (runway_km > 0) & (alt > 0)
    crash = ~flying & (alt <= 0)
    landed = ~flying & ~crash
    reward = jnp.where(flying, jnp.abs(target_alt - alt) * ALT_DIF_REWARD_SCALE,
                       jnp.where(crash, float(CRASH_PENALTY), alt * RWY_ALT_DIF_REWARD_SCALE))
    return reward, crash, landed


def intrusions(dist_nm, alt_difference):
    """Tell which intruders are too close: nearer than 5 NM and less than 1,000 ft above or below."""
    return (dist_nm < INTRUSION_DISTANCE) & (jnp.abs(alt_difference) < VERTICAL_MARGIN)


@dataclass(frozen=True)
class DescentTask(Task):
    """The task of ``DescentEnv-v0``."""

    action_frequency: int = ACTION_FREQUENCY     # updates per decision
    dt: float = 1.0                              # s, time of one update
    max_steps: int | None = MAX_EPISODE_STEPS           # decisions, then ``truncated``. None: no limit

    name = "descent"
    agents = ("KL001",)
    n_intruders: ClassVar[int] = 0
    n_slots = 1
    action_spec = (-1.0, 1.0, (1,))              # vertical speed
    info_keys = ("final_altitude",)

    @property
    def obs_spec(self):
        real = (-np.inf, np.inf)
        return {"altitude": (*real, 1), "vz": (*real, 1), "target_altitude": (*real, 1),
                "runway_distance": (*real, 1)}

    def jit_key(self):
        return (type(self), self.action_frequency, self.dt, self.max_steps)

    def start(self):
        """Give ``lat, lon, hdg`` [deg] of the agent at the reset."""
        return RWY_LAT, RWY_LON, 0.0

    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        alt0 = rs.randint(ALT_MIN, ALT_MAX)
        target_alt = alt0 + rs.randint(-TARGET_ALT_DIF, TARGET_ALT_DIF)
        lat0, lon0, hdg0 = self.start()
        gen.new_aircraft(rs)
        alt = np.float64(alt0)
        gs = np.float64(gen.vcas2tas(AC_SPD, alt))       # ground speed of the agent at its creation
        rows = [(lat0, lon0, hdg0, float(AC_SPD), alt, 0.0)]
        for _ in range(self.n_intruders):
            dpsi = rs.randint(45, 315)
            cpa = rs.randint(0, INTRUSION_DISTANCE)
            tlosh = rs.randint(100, int((DEFAULT_RWY_DIS*0.9)*1000/gs))
            average_tod = (DEFAULT_RWY_DIS*1000/gs) - 2*target_alt/ACTION_2_MS
            if tlosh > average_tod:
                dh = rs.randint(int(-alt + 500), int((target_alt - alt) + 100))
            else:
                dh = rs.randint(int((target_alt - alt) - 500), int((target_alt - alt) + 500))
            rows.append((*gen.creconfs(lat0, lon0, hdg0, gs, alt + dh, dpsi, cpa, tlosh), alt + dh,
                         gen.conflict_vertical_speed(0.0, dh, TIME_TO_VERTICAL_CONFLICT)))
            gen.new_aircraft(rs)
        return Scenario(*np.array(rows, dtype=float).T.copy(), np.array([target_alt], dtype=float))

    def reset(self, scenario):
        ac = kinematics.create(jnp.asarray(scenario.lat), scenario.lon, scenario.hdg, scenario.cas,
                               jnp.asarray(scenario.alt))
        vs = jnp.asarray(scenario.vs, ac.lat.dtype)
        count = jnp.zeros((), jnp.int32)
        state = State(ac._replace(vs=vs, selvs=vs), count, count, jnp.zeros((), ac.lat.dtype),
                      jnp.zeros((), bool))
        return state, self.observe(state, scenario), self.info(state)

    def command(self, ac, action):
        """Give the aircraft with the vertical command of the agent (row 0 of ``action``, ``[N, 1]``)."""
        a = jnp.asarray(action, ac.lat.dtype)
        agent = jnp.arange(ac.lat.shape[0]) == 0
        selalt, selvs = kinematics.vertical_speed_command(ac.alt, a[:, 0], ACTION_2_MS)
        return ac._replace(selalt=jnp.where(agent, selalt, ac.selalt),
                           selvs=jnp.where(agent, selvs, ac.selvs))

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep_vertical(ac, self.dt)

    def step(self, state, scenario, action):
        ac = self.command(state.ac, action)
        # A loop, not 30 copies of the update: the GPU compiler does not finish with the copies.
        ac, _ = lax.scan(lambda a, _: (self.fly(a)[0], None), ac, None, length=self.action_frequency)
        runway_km = obs.runway_distance(ac.lat[0], ac.lon[0], RWY_LAT, RWY_LON, DEFAULT_RWY_DIS)
        reward, crash, landed = end_rule(runway_km, ac.alt[0], scenario.target_alt[0])
        count = jnp.zeros((), jnp.int32)
        if self.n_intruders:
            _, dist_nm = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], ac.lat[1:], ac.lon[1:])
            count = jnp.sum(intrusions(dist_nm, ac.alt[0] - ac.alt[1:]), dtype=jnp.int32)
            reward = reward + count * INTRUSION_PENALTY
        final = jnp.where(crash, float(CRASH_PENALTY), jnp.where(landed, ac.alt[0], state.final_altitude))
        steps = state.steps + 1
        terminated, truncated = crash | landed, step_limit(steps, self.max_steps)
        new = State(ac, steps, state.total_intrusions + count, final, terminated | truncated)
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return new, Step(self.observe(new, scenario), full(reward), full(terminated), full(truncated),
                         terminated | truncated, self.info(new))

    def active(self, state):
        return (jnp.arange(self.n_slots) == 0) & ~state.done

    def observe(self, state, scenario):
        ac = state.ac
        out = {**obs.altitude_obs(ac.alt[0], ac.vs[0], ALT_MEAN, ALT_STD, VZ_MEAN, VZ_STD),
               **obs.target_altitude_obs(jnp.asarray(scenario.target_alt, ac.lat.dtype)[0], ALT_MEAN, ALT_STD),
               **obs.runway_obs(ac.lat[0], ac.lon[0], RWY_LAT, RWY_LON, DEFAULT_RWY_DIS,
                                RWY_DIS_MEAN, RWY_DIS_STD)}
        if self.n_intruders:
            out.update(obs.intruder_obs(0, ac.lat, ac.lon, ac.hdg, ac.tas, jnp.ones(self.n_slots, bool),
                                        self.n_intruders, alt=ac.alt, vs=ac.vs, alt_norm=ALT_STD))
        return obs.rows(out, self.n_slots)

    # ---- pictures ----
    def frame(self, state, scenario):
        ac, real = state.ac, jnp.ones(self.n_slots, bool)
        near = near_agent(ac, INTRUSION_DISTANCE, real) & (jnp.abs(ac.alt[0] - ac.alt) < VERTICAL_MARGIN)
        return frame_of(ac, real, near)

    def trace(self, state, scenario, action):
        def update(ac, _):
            ac, _ = self.fly(ac)
            return ac, self.frame(state._replace(ac=ac), scenario)
        _, frames = lax.scan(update, self.command(state.ac, action), None, length=self.action_frequency)
        return frames, jnp.ones(self.action_frequency, bool)

    def map(self, scenario):
        return {"target_alt": float(scenario.target_alt[0])}

    def info(self, state):
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return {k: full(getattr(state, k)) for k in self.info_keys}


@dataclass(frozen=True)
class VerticalCRTask(DescentTask):
    """The task of ``VerticalCREnv-v0``: the descent with five intruders and another start."""

    name = "vertical_cr"
    n_intruders: ClassVar[int] = NUM_INTRUDERS
    n_slots = 1 + NUM_INTRUDERS
    info_keys = ("total_intrusions", "final_altitude")

    @property
    def obs_spec(self):
        unit, real, n = (-1.0, 1.0), (-np.inf, np.inf), NUM_INTRUDERS
        return {**super().obs_spec,
                "x_r": (*real, n), "y_r": (*real, n), "vx_r": (*real, n), "vy_r": (*real, n),
                "cos_track": (*unit, n), "sin_track": (*unit, n), "intruder_distance": (*real, n),
                "altitude_difference": (*real, n), "vz_difference": (*real, n)}

    def start(self):
        return (*gen.get_point_at_distance(RWY_LAT, RWY_LON, DEFAULT_RWY_DIS, 270), 90.0)
