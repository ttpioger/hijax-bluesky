"""The task ``MergeEnv-v0`` of BlueSky Gym.

One ownship (A320, CAS 100 m/s, altitude 10,000 m) approaches a fix and then
the runway. Nineteen intruders follow the same two-waypoint route, FIX then
RWY, with LNAV on and VNAV off. One decision is ten updates of five seconds.

The reference stores distances returned by ``kwikqdrdist`` in NM. The 4, 10
and 20 NM rules below therefore use NM directly; ``obs.drift`` is in km and is
not used for those rules. The observation is computed before the reward, as in
the reference. In particular, the observation of the fix-capture decision still
targets FIX and has ``faf_reached == 0``; the next observation targets RWY.

The route is initialized with ``route.init`` at reset. BlueSky executes its
queued ADDWPT commands at the first update; the flight comparison starts at
that update, where the two representations agree. Two resets without an update
are deliberately not copied: BlueSky retains a leftover command queue there
(decision C1, claim G2).
"""

from dataclasses import dataclass
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import geo, kinematics, perf, route
from ..constants import NM2KM
from . import gen, obs
from .base import Step, Task, frame_of, near_agent, step_limit

DISTANCE_MARGIN = 10.0       # NM, despite the km comment in the reference
REACH_REWARD = 1.0
DRIFT_PENALTY = -0.1
INTRUSION_PENALTY = -1.0
INTRUSION_DISTANCE = 4.0     # NM
SPAWN_DISTANCE_MIN = 50.0    # km, argument of get_point_at_distance
SPAWN_DISTANCE_MAX = 200.0
INTRUDER_DISTANCE_MIN = 20.0
INTRUDER_DISTANCE_MAX = 500.0
D_HEADING = 15.0             # deg
D_SPEED = 20.0               # knots, as in SpeedAction
AC_SPD = 100.0               # m/s CAS
ACTION_FREQUENCY = 10
NUM_AC = 20
NUM_AC_STATE = 5
ALTITUDE = 10000.0           # m
MAX_EPISODE_STEPS = 50
RWY_LAT = 52.36239301495972
RWY_LON = 4.713195734579777
FIX_LAT = RWY_LAT
FIX_LON = RWY_LON + (200.0 / 60.0) / np.cos(np.radians(RWY_LAT))

OBS_KEYS = (
    "cos_drift", "sin_drift", "airspeed", "waypoint_distance", "faf_reached",
    "x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance",
)


class Scenario(NamedTuple):
    """One merge episode before its start. Row 0 is the ownship."""

    lat: np.ndarray          # [N] deg, explicit signed spawn headings are in hdg
    lon: np.ndarray          # [N] deg
    hdg: np.ndarray          # [N] deg
    cas: np.ndarray          # [N] m/s CAS
    wpt_lat: np.ndarray      # [1] deg, raw FIX target of the ownship
    wpt_lon: np.ndarray      # [1] deg
    rwy_lat: np.ndarray      # [1] deg, raw RWY target after the fix
    rwy_lon: np.ndarray      # [1] deg
    route_lat: np.ndarray    # [N, W] deg, wrapped LNAV waypoints after spawn
    route_lon: np.ndarray    # [N, W] deg
    route_nwp: np.ndarray    # [N] int, 0 for ownship and padding, 2 for intruders
    ac_mask: np.ndarray      # [N] bool


class State(NamedTuple):
    """Merge state, including the late reference flags and drift counters."""

    ac: kinematics.Aircraft
    lnav: route.Lnav
    steps: jnp.ndarray          # [] int, decisions
    wpt_reach: jnp.ndarray      # [] int, 0 = FIX target, 1 = RWY target
    faf_reached: jnp.ndarray    # [] int, info counter 0, 1 or 2
    drift_sum: jnp.ndarray      # [] rad, sum of absolute drift of decisions
    drift_n: jnp.ndarray        # [] int, number of drift samples
    total_intrusions: jnp.ndarray  # [] int, sum over decisions
    done: jnp.ndarray           # [] bool


def _wrap_lat(value):
    return (value + 90.0) % 180.0 - 90.0


def _wrap_lon(value):
    return (value + 180.0) % 360.0 - 180.0


def scenario_arrays(lat, lon, hdg, cas, wpt_lat=FIX_LAT, wpt_lon=FIX_LON,
                    rwy_lat=RWY_LAT, rwy_lon=RWY_LON, route_lat=None, route_lon=None,
                    route_nwp=None, ac_mask=None, n_slots=NUM_AC):
    """Give merge scenario arrays, padding aircraft when ``n_slots`` is larger.

    Custom route arrays are accepted for small route tests and are not wrapped
    again. By default each real intruder gets wrapped FIX and RWY waypoints.
    """
    lat, lon, hdg, cas = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (lat, lon, hdg, cas))
    n = len(lat)
    if n == 0 or n > n_slots or any(len(v) != n for v in (lon, hdg, cas)):
        raise ValueError("inconsistent aircraft arrays or too many aircraft")
    pad = n_slots - n
    if pad:
        lat = np.concatenate([lat, np.repeat(lat[:1], pad)])
        lon = np.concatenate([lon, np.repeat(lon[:1], pad)])
        hdg = np.concatenate([hdg, np.repeat(hdg[:1], pad)])
        cas = np.concatenate([cas, np.repeat(cas[:1], pad)])
    if ac_mask is None:
        ac_mask = np.arange(n_slots) < n
    else:
        ac_mask = np.asarray(ac_mask, dtype=bool)
        if ac_mask.shape != (n_slots,):
            raise ValueError("ac_mask has the wrong shape")
    if route_lat is None:
        route_lat = np.zeros((n_slots, 2), dtype=float)
        route_lon = np.zeros((n_slots, 2), dtype=float)
        for i in range(1, n):
            route_lat[i] = (_wrap_lat(FIX_LAT), _wrap_lat(RWY_LAT))
            route_lon[i] = (_wrap_lon(FIX_LON), _wrap_lon(RWY_LON))
    else:
        route_lat = np.asarray(route_lat, dtype=float)
        route_lon = np.asarray(route_lon, dtype=float)
        if route_lat.shape != route_lon.shape or route_lat.shape[0] != n_slots:
            raise ValueError("route arrays have the wrong shape")
    if route_nwp is None:
        route_nwp = np.zeros(n_slots, dtype=np.int32)
        route_nwp[1:n] = route_lat.shape[1]
    else:
        route_nwp = np.asarray(route_nwp, dtype=np.int32)
        if route_nwp.shape != (n_slots,):
            raise ValueError("route_nwp has the wrong shape")
    return Scenario(
        lat, lon, hdg, cas,
        np.atleast_1d(np.asarray(wpt_lat, dtype=float)),
        np.atleast_1d(np.asarray(wpt_lon, dtype=float)),
        np.atleast_1d(np.asarray(rwy_lat, dtype=float)),
        np.atleast_1d(np.asarray(rwy_lon, dtype=float)),
        route_lat, route_lon, route_nwp, ac_mask)


def _random_streams(rng):
    """Give the Python and NumPy streams of decision B.

    An integer seeds both streams as the recorder does. A ``random.Random`` is
    used directly, with the global NumPy stream for Traffic.cre's ADSB draws.
    A NumPy ``Generator`` contributes one integer seed. A NumPy ``RandomState``
    is intentionally not accepted: it is not the Python random API of merge.
    A pair (Python stream, NumPy stream) is used as it is (``MergeTask.streams``).
    """
    if isinstance(rng, tuple):
        py_rng, np_rng = rng
        return py_rng, np_rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        seed = int(rng)
        return random.Random(seed), np.random.RandomState(seed)
    if isinstance(rng, random.Random):
        return rng, np.random
    if isinstance(rng, np.random.Generator):
        seed = int(rng.integers(0, 2**32, dtype=np.uint64))
        return random.Random(seed), np.random.RandomState(seed)
    raise TypeError(f"merge.generate needs an integer, random.Random or numpy Generator; got {type(rng)}")


def distance_rules(target_nm, intruder_nm, wpt_reach):
    """The 4, 10 and 20 NM rules, with strict ``<`` comparisons.

    ``fix`` is the one-time FIX capture; ``runway`` is runway termination.
    ``intrusions`` is the number of intruders within 4 NM in this decision.
    """
    fix = (target_nm < DISTANCE_MARGIN) & (wpt_reach != 1)
    runway = (target_nm < 2 * DISTANCE_MARGIN) & (wpt_reach == 1)
    intrusions = jnp.sum(intruder_nm < INTRUSION_DISTANCE)
    return fix, runway, intrusions


@dataclass(frozen=True)
class MergeTask(Task):
    """The task of ``MergeEnv-v0``."""

    action_frequency: int = ACTION_FREQUENCY
    dt: float = 5.0
    max_steps: int | None = MAX_EPISODE_STEPS     # decisions, then ``truncated``. None: no limit
    phase: int = perf.CR             # static OpenAP phase number

    name = "merge"
    agents = ("KL001",)
    n_slots = NUM_AC
    action_spec = (-1.0, 1.0, (2,))  # heading change, speed change
    info_keys = ("faf_reach", "average_drift", "total_intrusions")

    def __post_init__(self):
        if self.action_frequency < 1:
            raise ValueError("action_frequency must be 1 or more.")
        # The altitude is deliberately a constant of this task, not a runtime
        # array (that is P5). Check the static phase against that altitude.
        perf.check_phase(self.phase, ALTITUDE)

    @property
    def obs_spec(self):
        unit, real, n = (-1.0, 1.0), (-np.inf, np.inf), NUM_AC_STATE
        return {
            "cos_drift": (*unit, 1), "sin_drift": (*unit, 1), "airspeed": (*real, 1),
            "waypoint_distance": (*real, 1), "faf_reached": (0.0, 1.0, 1),
            "x_r": (*real, n), "y_r": (*real, n), "vx_r": (*real, n), "vy_r": (*real, n),
            "cos_track": (*unit, n), "sin_track": (*unit, n), "intruder_distance": (*real, n),
        }

    def jit_key(self):
        return (type(self), self.action_frequency, self.dt, self.max_steps, self.phase)

    def scenario(self, lat, lon, hdg, cas, **kwargs):
        return scenario_arrays(lat, lon, hdg, cas, **kwargs)

    def streams(self, seed=None):
        """Give the Python and the NumPy stream. None: the two global ones, as the reference."""
        return (random, np.random) if seed is None else (random.Random(seed), np.random.RandomState(seed))

    def generate(self, rng):
        """Generate the reference scenario with decision B's two RNG streams."""
        py_rng, np_rng = _random_streams(rng)
        rows = []
        bearing = 90.0 + py_rng.uniform(-D_HEADING, D_HEADING)
        distance = py_rng.uniform(SPAWN_DISTANCE_MIN, SPAWN_DISTANCE_MAX)
        lat, lon = gen.get_point_at_distance(FIX_LAT, FIX_LON, distance, bearing)
        rows.append((lat, lon, bearing - 180.0, AC_SPD))
        gen.new_aircraft(np_rng)  # Traffic.cre's ADSB draw
        for _ in range(NUM_AC - 1):
            bearing = 90.0 + py_rng.uniform(-D_HEADING, D_HEADING)
            distance = py_rng.uniform(INTRUDER_DISTANCE_MIN, INTRUDER_DISTANCE_MAX)
            lat, lon = gen.get_point_at_distance(FIX_LAT, FIX_LON, distance, bearing)
            rows.append((lat, lon, bearing - 180.0, AC_SPD))
            gen.new_aircraft(np_rng)
        col = lambda k: np.asarray([row[k] for row in rows], dtype=float)
        return self.scenario(col(0), col(1), col(2), col(3))

    def reset(self, scenario):
        ac = kinematics.create(jnp.asarray(scenario.lat), jnp.asarray(scenario.lon),
                               jnp.asarray(scenario.hdg), jnp.asarray(scenario.cas), ALTITUDE)
        zero = jnp.zeros((), ac.lat.dtype)
        count = jnp.zeros((), jnp.int32)
        state = State(ac, route.init(ac, scenario), count, count, count, zero, count, count,
                      jnp.zeros((), bool))
        observation, _, _ = self._observe(state, scenario)
        return state, observation, self.info(state)

    def command(self, ac, action):
        """Apply the action to ownship only; intruders keep their LNAV track."""
        a = jnp.asarray(action, ac.lat.dtype)
        agent = jnp.arange(ac.lat.shape[0]) == 0
        return ac._replace(
            ap_trk=jnp.where(agent, kinematics.heading_command(ac.hdg, a[:, 0], D_HEADING), ac.ap_trk),
            selspd=jnp.where(agent, kinematics.speed_command(ac.cas, a[:, 1], D_SPEED), ac.selspd))

    def fly(self, ac):
        """Fly one five-second update in the static CR phase."""
        return kinematics.substep(ac, self.dt, ALTITUDE, phase=self.phase)

    def command_state(self, state, action):
        """Apply one decision's commands without changing route state."""
        return state._replace(ac=self.command(state.ac, action))

    def flight_update(self, state, scenario):
        """Route logic followed by one flight update, for replay and ``step``."""
        lnav, ap_trk = route.update(state.lnav, state.ac, scenario)
        ac, aux = self.fly(state.ac._replace(ap_trk=ap_trk))
        return state._replace(ac=ac, lnav=lnav), aux

    def _observe(self, state, scenario):
        """Give the row observation and the scalar values used by reward.

        The first geodesic call is the reference's stored waypoint distance and
        drift. ``waypoint_obs`` makes its own call, just as the reference does.
        """
        ac = state.ac
        target_lat = jnp.where(state.wpt_reach == 0, scenario.wpt_lat[0], scenario.rwy_lat[0])
        target_lon = jnp.where(state.wpt_reach == 0, scenario.wpt_lon[0], scenario.rwy_lon[0])
        qdr, target_nm = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], target_lat, target_lon)
        drift_deg = obs.bound_angle_branches(ac.hdg[0] - qdr)
        waypoint = obs.waypoint_obs(ac.lat[0], ac.lon[0], ac.hdg[0],
                                    jnp.asarray([target_lat]), jnp.asarray([target_lon]), 1,
                                    float(250 * NM2KM))
        out = {
            "cos_drift": waypoint["cos_drift"], "sin_drift": waypoint["sin_drift"],
            **obs.airspeed_obs(ac.tas[0], 0.0, 1.0),
            "waypoint_distance": waypoint["waypoint_distance"],
            "faf_reached": jnp.asarray(state.wpt_reach, ac.lat.dtype)[None],
            **obs.intruder_obs(0, ac.lat, ac.lon, ac.hdg, ac.tas, scenario.ac_mask,
                               NUM_AC_STATE, pos_norm=1_000_000, spd_norm=150, dist_norm=250),
        }
        assert tuple(out) == OBS_KEYS
        return obs.rows(out, self.n_slots), drift_deg, target_nm

    def observe(self, state, scenario):
        return self._observe(state, scenario)[0]

    def info(self, state):
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return {
            "faf_reach": full(state.faf_reached),
            "average_drift": full(state.drift_sum / state.drift_n),
            "total_intrusions": full(state.total_intrusions),
        }

    def step(self, state, scenario, action):
        state = self.command_state(state, action)
        for _ in range(self.action_frequency):
            state, _ = self.flight_update(state, scenario)
        current = state
        ac = current.ac
        observation, drift_deg, target_nm = self._observe(current, scenario)
        _, intruder_nm = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], ac.lat[1:], ac.lon[1:])
        # Padding rows are not aircraft. They must not count as intruders.
        intruder_nm = jnp.where(scenario.ac_mask[1:], intruder_nm, jnp.inf)
        fix, runway, intrusions = distance_rules(target_nm, intruder_nm, state.wpt_reach)
        drift = jnp.abs(jnp.deg2rad(drift_deg))
        reward = fix * REACH_REWARD + drift * DRIFT_PENALTY + intrusions * INTRUSION_PENALTY
        wpt_reach = jnp.where(fix, 1, state.wpt_reach)
        faf_reached = jnp.where(fix, 1, jnp.where(runway, 2, state.faf_reached))
        steps = state.steps + 1
        truncated = step_limit(steps, self.max_steps)
        terminated = runway
        new = current._replace(
            steps=steps, wpt_reach=wpt_reach, faf_reached=faf_reached,
            drift_sum=state.drift_sum + drift, drift_n=state.drift_n + 1,
            total_intrusions=state.total_intrusions + intrusions,
            done=terminated | truncated)
        full = lambda v: jnp.broadcast_to(v, (self.n_slots,))
        return new, Step(observation, full(reward), full(terminated), full(truncated),
                         terminated | truncated, self.info(new))

    # ---- pictures ----
    def frame(self, state, scenario):
        real = jnp.asarray(scenario.ac_mask, bool)
        return frame_of(state.ac, real, near_agent(state.ac, INTRUSION_DISTANCE, real))

    def trace(self, state, scenario, action):
        state, frames = self.command_state(state, action), []
        for _ in range(self.action_frequency):
            state, _ = self.flight_update(state, scenario)
            frames.append(self.frame(state, scenario))
        return jax.tree.map(lambda *v: jnp.stack(v), *frames), jnp.ones(self.action_frequency, bool)

    def map(self, scenario):
        return {}                      # the fix, the runway and the corridor are the same in each episode

    def active(self, state):
        return (jnp.arange(self.n_slots) == 0) & ~state.done
