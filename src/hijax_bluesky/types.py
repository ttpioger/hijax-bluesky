"""Data types of the simulator. Each type is a tuple of arrays (a JAX pytree).

Sizes come from the array shapes: N aircraft, A areas, V vertices per area,
S sector vertices, W route waypoints. A mask or a count tells which entries are real.
"""

from typing import NamedTuple

import jax.numpy as jnp

from .perf import A320, PerfParams
from .constants import ALTITUDE, D_HEADING, D_SPEED, FT, SIM_DT
from .kinematics import Aircraft
from .route import Lnav

__all__ = ["Aircraft", "Done", "EnvParams", "Events", "Lnav", "Metrics", "ScenarioArrays", "State",
           "check_params"]


class EnvParams(NamedTuple):
    """Fixed values of the environment. Defaults are the competition values.

    These are Python values, not arrays. Do not give them as an argument of a
    ``jit`` function; bind them with ``functools.partial`` or a closure.
    """

    action_frequency: int = 10         # simulator updates per decision (seconds when ``dt`` is 1)
    time_limit: float = 3000.0         # s, the episode stops at this simulated time
    intrusion_nm: float = 5.0          # NM, two aircraft nearer than this are in intrusion
    goal_km: float = 5.0               # km, capture radius of the goal
    d_heading: float = D_HEADING       # deg, heading change for action 1
    d_speed: float = D_SPEED           # speed change for action 1
    altitude: float = ALTITUDE         # m, constant, the same for all aircraft
    perf: PerfParams = A320
    dt: float = SIM_DT                 # s, simulated time of one simulator update


# The performance model of this version is that of level flight in the BlueSky
# flight phase "unknown" (NA): above 75 ft (below is the ground phase) and below
# 10,000 ft (from there level flight is the cruise phase, with another thrust segment).
LEVEL_ALTITUDE_MIN = 75.0 * FT         # m, not included
LEVEL_ALTITUDE_MAX = 10000.0 * FT      # m, not included


def check_params(params):
    """Raise ``ValueError`` if this version cannot fly with ``params``. Runs outside ``jit``."""
    if not params.dt > 0:
        raise ValueError(f"dt is {params.dt}. It must be more than 0.")
    if params.action_frequency < 1:
        raise ValueError("action_frequency must be 1 or more.")
    if not LEVEL_ALTITUDE_MIN < params.altitude < LEVEL_ALTITUDE_MAX:
        raise ValueError(
            f"altitude is {params.altitude} m. This version flies level between "
            f"{LEVEL_ALTITUDE_MIN} m (75 ft) and {LEVEL_ALTITUDE_MAX} m (10,000 ft), limits not included.")


class ScenarioArrays(NamedTuple):
    """One episode as padded arrays. ``scenario_np.to_arrays`` makes it."""

    start_lat: jnp.ndarray     # [N] deg
    start_lon: jnp.ndarray     # [N] deg
    start_hdg: jnp.ndarray     # [N] deg
    start_cas: jnp.ndarray     # [N] m/s CAS
    goal_lat: jnp.ndarray      # [N] deg
    goal_lon: jnp.ndarray      # [N] deg
    ac_mask: jnp.ndarray       # [N] bool, False = padding
    agent_mask: jnp.ndarray    # [N] bool, True = agent (action, goal, counters). False = intruder
    route_lat: jnp.ndarray     # [N, W] deg, route waypoints after the spawn point. W can be 0
    route_lon: jnp.ndarray     # [N, W] deg
    route_nwp: jnp.ndarray     # [N] int, number of real route waypoints. 0 = no route
    areas: jnp.ndarray         # [A, V, 2] (lat, lon) deg, open rings
    area_nvert: jnp.ndarray    # [A] int, number of real vertices. 0 = padding area
    sector: jnp.ndarray        # [S, 2] (lat, lon) deg, open ring
    sector_nvert: jnp.ndarray  # [] int, number of real sector vertices


class Metrics(NamedTuple):
    """Total counters since the reset, one value per aircraft. Times are in seconds.

    The counters of an intruder stay 0.
    """

    flight_time: jnp.ndarray
    waypoint_reached: jnp.ndarray         # int, 0 or 1
    intrusion_events: jnp.ndarray         # int
    intrusion_time: jnp.ndarray           # seconds times number of intruders
    sector_exit_events: jnp.ndarray       # int
    time_outside_sector: jnp.ndarray
    restricted_area_events: jnp.ndarray   # int
    time_in_restricted_area: jnp.ndarray


class State(NamedTuple):
    """Full state of one episode."""

    ac: Aircraft
    lnav: Lnav                 # route state of the intruders
    alive: jnp.ndarray         # [N] bool. False = padding, removed at the goal, or episode end.
                               # An intruder is alive until the episode ends
    time: jnp.ndarray          # [] s, simulated time
    metrics: Metrics
    in_intrusion: jnp.ndarray  # [N, N] bool, pairs in intrusion at the last second
    in_area: jnp.ndarray       # [N, A] bool, aircraft in area at the last second
    outside: jnp.ndarray       # [N] bool, aircraft outside the sector at the last second


class Events(NamedTuple):
    """Raw terms of one decision step, one value per aircraft. No weights."""

    reached: jnp.ndarray            # int, 1 = goal captured in this step
    intrusion_time: jnp.ndarray     # s times number of intruders
    new_intrusions: jnp.ndarray     # int
    area_time: jnp.ndarray          # s
    new_area_entries: jnp.ndarray   # int
    outside_time: jnp.ndarray       # s
    new_sector_exits: jnp.ndarray   # int
    seconds: jnp.ndarray            # s flown in this step


class Done(NamedTuple):
    """End flags of one decision step."""

    terminated: jnp.ndarray  # [N] bool, agent removed at its goal in this step
    truncated: jnp.ndarray   # [N] bool, agent stopped by the time limit in this step
    episode: jnp.ndarray     # [] bool, no aircraft flies after this step
