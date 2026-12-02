"""Scored metrics of one second. Mirror of ``_update_metrics`` of the MA environment.

Reference: ``bluesky_zoo/competition/competition.py:385-435``.
"""

import jax
import jax.numpy as jnp

from . import geo
from .constants import NM2KM
from .polygon import point_in_polygon
from .types import EnvParams, Metrics, State


def zeros(n, dtype):
    """Give counters at zero for ``n`` aircraft."""
    f = jnp.zeros(n, dtype)
    i = jnp.zeros(n, jnp.int32)
    return Metrics(flight_time=f, waypoint_reached=i, intrusion_events=i, intrusion_time=f,
                   sector_exit_events=i, time_outside_sector=f, restricted_area_events=i,
                   time_in_restricted_area=f)


def update(state, scenario, dt, params=EnvParams()):
    """Add one sample of ``dt`` seconds to the counters of the alive aircraft.

    The function does not remove an aircraft that reaches its goal. Thus that
    aircraft still counts as an intruder for the others in this second, as in
    the reference. ``dt = 0`` is the sample at the reset; it can count events.
    """
    ac, m, act = state.ac, state.metrics, state.alive
    lat, lon = ac.lat, ac.lon
    n = lat.shape[0]
    dt = jnp.asarray(dt, lat.dtype)

    # intrusions: row i is "from aircraft i", as in the reference loop
    _, d_nm = geo.kwikqdrdist(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    pair = act[:, None] & act[None, :] & ~jnp.eye(n, dtype=bool)
    now_intr = pair & (d_nm < params.intrusion_nm)
    new_intr = jnp.sum(now_intr & ~state.in_intrusion, axis=1, dtype=jnp.int32)
    n_intr = jnp.sum(now_intr, axis=1, dtype=jnp.int32)

    # restricted areas
    inside = jax.vmap(lambda v, nv: point_in_polygon(lat, lon, v, nv), out_axes=1)(
        scenario.areas, scenario.area_nvert)
    now_area = inside & act[:, None]
    new_area = jnp.sum(now_area & ~state.in_area, axis=1, dtype=jnp.int32)
    in_any = jnp.any(now_area, axis=1)

    # sector
    outside = act & ~point_in_polygon(lat, lon, scenario.sector, scenario.sector_nvert)
    new_exit = (outside & ~state.outside).astype(jnp.int32)

    # goal capture
    _, d_goal_nm = geo.kwikqdrdist(lat, lon, scenario.goal_lat, scenario.goal_lon)
    reached = act & (d_goal_nm * NM2KM < params.goal_km)

    metrics = Metrics(
        flight_time=m.flight_time + act * dt,
        waypoint_reached=jnp.where(reached, 1, m.waypoint_reached),
        intrusion_events=m.intrusion_events + new_intr,
        intrusion_time=m.intrusion_time + n_intr * dt,
        sector_exit_events=m.sector_exit_events + new_exit,
        time_outside_sector=m.time_outside_sector + outside * dt,
        restricted_area_events=m.restricted_area_events + new_area,
        time_in_restricted_area=m.time_in_restricted_area + in_any * dt,
    )
    return state._replace(
        metrics=metrics,
        in_intrusion=jnp.where(act[:, None], now_intr, state.in_intrusion),
        in_area=jnp.where(act[:, None], now_area, state.in_area),
        outside=jnp.where(act, outside, state.outside),
    )
