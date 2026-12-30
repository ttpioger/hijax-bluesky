"""Observation parts of the BlueSky Gym tasks, for one aircraft. Pure JAX.

Mirror of the observation classes of ``core/observations.py`` of the reference
repo. The reference calls ``bs.tools.geo.kwikqdrdist``, the compiled BlueSky
function, so this module uses ``geo.kwikqdrdist_compiled``.

Each function gives a dict ``{key: [slots]}`` for one aircraft. Equal distances
in a sort: the lower index comes first (NumPy ``argsort`` in the reference gives
no fixed order for equal values).
"""

import jax.numpy as jnp

from .. import geo
from ..constants import NM2KM


def bound_angle(angle_deg):
    """Put an angle [deg] in -180 to 180. Mirror of ``_bound_angle``."""
    return ((angle_deg + 180) % 360) - 180


def bound_angle_branches(angle_deg):
    """Mirror of ``fn.bound_angle_positive_negative_180`` (two branches, other last bits)."""
    return jnp.where(angle_deg > 180, -(360 - angle_deg),
                     jnp.where(angle_deg < -180, 360 + angle_deg, angle_deg))


def _slots(values, order, filled, n):
    """Give ``values[order]`` where ``filled``, else 0, in ``n`` slots."""
    out = jnp.where(filled, values[order], 0.0)
    return jnp.pad(out, (0, n - out.shape[0]))


def _nearest(dist, valid, n):
    order = jnp.argsort(jnp.where(valid, dist, jnp.inf))[:n]
    return order, valid[order]


def drift(lat, lon, hdg, wpt_lat, wpt_lon):
    """Give ``drift [deg], distance [km]`` to a waypoint, as the reference environments keep them.

    drift = ``fn.bound_angle_positive_negative_180(hdg - qdr)``.
    """
    qdr, dist = geo.kwikqdrdist_compiled(lat, lon, wpt_lat, wpt_lon)
    return bound_angle_branches(hdg - qdr), dist * NM2KM


def drift_obs(lat, lon, hdg, wpt_lat, wpt_lon):
    """Mirror of ``DriftObservation`` with the bearing to one waypoint as the target heading."""
    qdr, _ = geo.kwikqdrdist_compiled(lat, lon, wpt_lat, wpt_lon)
    rad = jnp.deg2rad(bound_angle(hdg - qdr))
    return {"cos_drift": jnp.cos(rad)[None], "sin_drift": jnp.sin(rad)[None]}


def airspeed_obs(tas, spd_mean, spd_std):
    """Mirror of ``OwnAirspeedObservation``."""
    return {"airspeed": ((tas - spd_mean) / spd_std)[None]}


def altitude_obs(alt, vs, alt_mean, alt_std, vz_mean, vz_std):
    """Mirror of ``OwnAltitudeObservation``."""
    return {"altitude": ((alt - alt_mean) / alt_std)[None], "vz": ((vs - vz_mean) / vz_std)[None]}


def target_altitude_obs(target_alt, alt_mean, alt_std):
    """Mirror of ``TargetAltitudeObservation``."""
    return {"target_altitude": ((target_alt - alt_mean) / alt_std)[None]}


def runway_distance(lat, lon, rwy_lat, rwy_lon, default_distance):
    """Give ``default_distance`` minus the distance to the runway point [km]. Negative: past it."""
    _, dist = geo.kwikqdrdist_compiled(rwy_lat, rwy_lon, lat, lon)
    return default_distance - dist * NM2KM


def runway_obs(lat, lon, rwy_lat, rwy_lon, default_distance, dist_mean, dist_std):
    """Mirror of ``RunwayDistanceObservation``."""
    remaining = runway_distance(lat, lon, rwy_lat, rwy_lon, default_distance)
    return {"runway_distance": ((remaining - dist_mean) / dist_std)[None]}


def waypoint_obs(lat, lon, hdg, wpt_lat, wpt_lon, n, distance_norm, reached=None):
    """Mirror of ``WaypointObservation``: the ``n`` nearest waypoints.

    wpt_lat, wpt_lon: ``[W]``. reached: ``[W]`` or None; it adds the key ``waypoint_status``.
    """
    qdr, dist = geo.kwikqdrdist_compiled(lat, lon, wpt_lat, wpt_lon)
    order, filled = _nearest(dist, jnp.ones(dist.shape, bool), n)
    rad = jnp.deg2rad(bound_angle(hdg - qdr))
    out = {
        "cos_drift": _slots(jnp.cos(rad), order, filled, n),
        "sin_drift": _slots(jnp.sin(rad), order, filled, n),
        "waypoint_distance": _slots(dist * NM2KM, order, filled, n) / distance_norm,
    }
    if reached is not None:
        out["waypoint_status"] = _slots(jnp.asarray(reached, dist.dtype), order, filled, n)
    return out


def intruder_obs(i, lat, lon, hdg, tas, valid, n, pos_norm=1_000_000, spd_norm=150, dist_norm=250,
                 alt=None, vs=None, alt_norm=3000):
    """Mirror of ``IntruderObservation`` (body frame, sorted by distance) for aircraft ``i``.

    lat, lon, hdg, tas: ``[N]``, all aircraft. valid: ``[N]`` bool, the aircraft that exist.
    x = ahead, y = right. alt, vs: ``[N]`` or None; they add the keys ``altitude_difference`` and
    ``vz_difference`` (``include_vertical`` of the reference).
    """
    brg, d_nm = geo.kwikqdrdist_compiled(lat[i], lon[i], lat, lon)
    order, filled = _nearest(d_nm, valid & (jnp.arange(lat.shape[0]) != i), n)
    own = jnp.deg2rad(hdg[i])
    vn_own = jnp.cos(own) * tas[i]
    ve_own = jnp.sin(own) * tas[i]
    int_rad = jnp.deg2rad(hdg)
    vn_r = jnp.cos(int_rad) * tas - vn_own
    ve_r = jnp.sin(int_rad) * tas - ve_own
    dist_m = d_nm * NM2KM * 1000
    rel_rad = jnp.deg2rad(brg - hdg[i])
    vx = vn_r * jnp.cos(own) + ve_r * jnp.sin(own)
    vy = -vn_r * jnp.sin(own) + ve_r * jnp.cos(own)
    track = jnp.arctan2(vy, vx)
    pick = lambda values: _slots(values, order, filled, n)
    out = {
        "x_r": pick(dist_m * jnp.cos(rel_rad)) / pos_norm,
        "y_r": pick(dist_m * jnp.sin(rel_rad)) / pos_norm,
        "vx_r": pick(vx) / spd_norm,
        "vy_r": pick(vy) / spd_norm,
        "cos_track": pick(jnp.cos(track)),
        "sin_track": pick(jnp.sin(track)),
        "intruder_distance": pick(d_nm) / dist_norm,
    }
    if alt is not None:
        out["altitude_difference"] = pick(alt - alt[i]) / alt_norm
        out["vz_difference"] = pick(vs - vs[i])
    return out


def obstacle_obs(lat, lon, hdg, obs_lat, obs_lon, obs_radius, n, distance_norm, radius_norm):
    """Mirror of ``ObstacleObservation``: the ``n`` nearest obstacle centres. ``obs_*``: ``[K]``."""
    qdr, dist = geo.kwikqdrdist_compiled(lat, lon, obs_lat, obs_lon)
    order, filled = _nearest(dist, jnp.ones(dist.shape, bool), n)
    rad = jnp.deg2rad(bound_angle(hdg - qdr))
    pick = lambda values: _slots(values, order, filled, n)
    return {
        "obstacle_distance": pick(dist * NM2KM) / distance_norm,
        "obstacle_cos_bearing": pick(jnp.cos(rad)),
        "obstacle_sin_bearing": pick(jnp.sin(rad)),
        "obstacle_radius": pick(jnp.asarray(obs_radius, dist.dtype)) / radius_norm,
    }


def rows(obs, n_slots):
    """Give ``{key: [n_slots, size]}`` from the observation of aircraft 0. The other rows are zeros."""
    return {k: jnp.zeros((n_slots,) + v.shape, v.dtype).at[0].set(v) for k, v in obs.items()}
