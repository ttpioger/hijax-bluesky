"""Data types of the simulator. Each type is a tuple of arrays (a JAX pytree).

Sizes come from the array shapes: N aircraft, A areas, V vertices per area,
S sector vertices. A mask or a count tells which entries are real.
"""

from typing import NamedTuple

import jax.numpy as jnp

from . import perf
from .constants import ALTITUDE, D_HEADING, D_SPEED
from .kinematics import Aircraft

__all__ = ["Aircraft", "Done", "EnvParams", "Events", "Metrics", "ScenarioArrays", "State"]


class EnvParams(NamedTuple):
    """Fixed values of the environment. Defaults are the competition values.

    These are Python values, not arrays. Do not give them as an argument of a
    ``jit`` function; bind them with ``functools.partial`` or a closure.
    """

    action_frequency: int = 10         # simulated seconds per decision
    time_limit: float = 3000.0         # s, the episode stops at this simulated time
    intrusion_nm: float = 5.0          # NM, two aircraft nearer than this are in intrusion
    goal_km: float = 5.0               # km, capture radius of the goal
    d_heading: float = D_HEADING       # deg, heading change for action 1
    d_speed: float = D_SPEED           # speed change for action 1
    altitude: float = ALTITUDE         # m, constant
    perf: perf.PerfParams = perf.A320


class ScenarioArrays(NamedTuple):
    """One episode as padded arrays. ``scenario_np.to_arrays`` makes it."""

    start_lat: jnp.ndarray     # [N] deg
    start_lon: jnp.ndarray     # [N] deg
    start_hdg: jnp.ndarray     # [N] deg
    start_cas: jnp.ndarray     # [N] m/s CAS
    goal_lat: jnp.ndarray      # [N] deg
    goal_lon: jnp.ndarray      # [N] deg
    ac_mask: jnp.ndarray       # [N] bool, False = padding
    areas: jnp.ndarray         # [A, V, 2] (lat, lon) deg, open rings
    area_nvert: jnp.ndarray    # [A] int, number of real vertices. 0 = padding area
    sector: jnp.ndarray        # [S, 2] (lat, lon) deg, open ring
    sector_nvert: jnp.ndarray  # [] int, number of real sector vertices


class Metrics(NamedTuple):
    """Total counters since the reset, one value per aircraft. Times are in seconds."""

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
    alive: jnp.ndarray         # [N] bool. False = padding, removed at the goal, or episode end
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

    terminated: jnp.ndarray  # [N] bool, removed at its goal in this step
    truncated: jnp.ndarray   # [N] bool, stopped by the time limit in this step
    episode: jnp.ndarray     # [] bool, no aircraft flies after this step
