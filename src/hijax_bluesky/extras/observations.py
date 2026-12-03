"""The observation of the reference multi-agent environment. Optional.

Mirror of ``CompetitionZooEnv._get_obs`` (``competition.py:327-337``) and of
the five observation classes that it uses (``core/observations.py`` of the
reference repo): waypoint, own airspeed, intruders (body frame, sorted by
distance), obstacles (circles, sorted by distance) and sector boundary points.

The reference calls ``bs.tools.geo.kwikqdrdist``. In the environment that is
the compiled BlueSky function, so this port uses ``geo.kwikqdrdist_compiled``
(not the scoring function ``geo.kwikqdrdist``; the last bits differ).

``static_np`` runs in NumPy, outside ``jit`` (it needs shapely). ``observe`` is
pure JAX and works with ``jit`` and ``vmap``.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import geo
from ..constants import NM2KM


class ObsParams(NamedTuple):
    """Scale values of the observation. Defaults are those of the reference environment."""

    goal_distance_norm: float = 170.0                        # km
    spd_mean: float = 150.0                                  # m/s, ``ac_spd`` of the environment
    spd_std: float = 20.0                                    # m/s
    pos_norm: float = 1_000_000                              # m
    spd_norm: float = 150                                    # m/s
    dist_norm: float = 250                                   # NM
    obstacle_distance_norm: float = 170.0                    # km
    obstacle_radius_norm: float = float(np.sqrt(1000.0 / np.pi))   # NM
    sector_distance_norm: float = 170.0                      # km


class ObsStatic(NamedTuple):
    """Values of one scenario that the observation needs and that do not change."""

    obstacle_lat: jnp.ndarray     # [K] deg, centre of the circle around each area
    obstacle_lon: jnp.ndarray     # [K] deg
    obstacle_radius: jnp.ndarray  # [K] NM
    n_obstacles: jnp.ndarray      # [] int, number of real areas
    sector_points: jnp.ndarray    # [M, 2] (lat, lon) deg, evenly spaced on the sector boundary


OBS_KEYS = (
    "cos_drift", "sin_drift", "waypoint_distance", "airspeed",
    "x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance",
    "obstacle_distance", "obstacle_cos_bearing", "obstacle_sin_bearing", "obstacle_radius",
    "sector_point_distance", "sector_point_cos_bearing", "sector_point_sin_bearing",
    "inside_sector",
)


def static_np(scenario, n_obstacles=5, n_sector_points=12, dtype=np.float64):
    """Give the ``ObsStatic`` of a ``scenario_gen.Scenario``.

    Mirror of the reset of the reference environment (``competition.py:219-231``)
    and of ``SectorBoundaryObservation``. ``n_obstacles`` is the number of
    obstacle slots. Raises ``ValueError`` if the scenario has more areas (the
    reference environment drops the farthest areas in that case; this port does not).
    """
    from ..scenario_gen import resample_perimeter      # needs shapely

    if len(scenario.obstacles) > n_obstacles:
        raise ValueError(f"The scenario has {len(scenario.obstacles)} areas. "
                         f"The maximum is {n_obstacles}.")
    c0, c1 = np.array(scenario.center)
    lat, lon, radius = (np.zeros(n_obstacles, dtype) for _ in range(3))
    for i, obstacle in enumerate(scenario.obstacles):
        # flat frame in NM around the centre, as ``latlong_to_nm`` / ``nm_to_latlong``
        verts_nm = np.array([[(v[0] - c0) * 60, (v[1] - c1) * 60 * np.cos(np.radians(c0))]
                             for v in obstacle.vertices])
        c_nm = verts_nm.mean(axis=0)
        radius[i] = float(np.max(np.hypot(verts_nm[:, 0] - c_nm[0], verts_nm[:, 1] - c_nm[1])))
        lat[i] = c0 + (c_nm[0] / 60)
        lon[i] = c1 + (c_nm[1] / (60 * np.cos(np.radians(c0))))
    points = resample_perimeter(scenario.sector, n_sector_points).astype(dtype)
    return ObsStatic(lat, lon, radius, np.asarray(len(scenario.obstacles), np.int32), points)


def _bound_angle(angle_deg):
    return ((angle_deg + 180) % 360) - 180


def _nearest_first(dist, valid, n_slots):
    """Give the column order (nearest valid first) and the mask of the filled slots."""
    order = jnp.argsort(jnp.where(valid, dist, jnp.inf), axis=1)[:, :n_slots]
    return order, jnp.take_along_axis(valid, order, axis=1)


def observe(state, scenario, static, params=ObsParams(), alive=None):
    """Give the observation of each aircraft: a dict of arrays ``[N, slots]``.

    alive: the aircraft that exist in the traffic. Default: ``state.alive``.
    The reference takes the last observation of an aircraft that reaches its
    goal before it removes the aircraft. For that case give the alive mask of
    before the second (see ``extras/zoo.py``).

    The row of an aircraft that is not alive has no meaning. Slots without an
    intruder or an obstacle are zeros. The intruder slots are ``N - 1``.
    Equal distances: the lower index comes first (NumPy ``argsort`` in the
    reference gives no fixed order for equal values).
    """
    ac = state.ac
    act = state.alive if alive is None else alive
    return _observe(ac.lat, ac.lon, ac.hdg, ac.tas, state.outside,
                    ac.lat[None, :], ac.lon[None, :], ac.hdg[None, :], ac.tas[None, :],
                    act[None, :], scenario, static, params)


def observe_rows(lat, lon, hdg, tas, outside, alive, scenario, static, params=ObsParams()):
    """Give the observation when each aircraft has its own picture of the traffic.

    lat, lon, hdg, tas: ``[N, N]``. Row ``i`` is the traffic that aircraft ``i``
    sees; ``[i, i]`` is aircraft ``i`` itself. alive: ``[N, N]`` bool, the
    aircraft that exist in the traffic of row ``i``. outside: ``[N]`` bool,
    aircraft ``i`` is outside the sector.

    ``extras/decisions.decision_ma`` uses this: an aircraft that reaches its
    goal sees the traffic of the second of its capture.
    """
    own = lambda a: jnp.diagonal(a)
    return _observe(own(lat), own(lon), own(hdg), own(tas), outside, lat, lon, hdg, tas, alive,
                    scenario, static, params)


def _observe(lat, lon, hdg, tas, outside, t_lat, t_lon, t_hdg, t_tas, t_alive, scenario, static,
             params):
    """lat, lon, hdg, tas, outside: ``[N]``, each aircraft. ``t_*``: its traffic, ``[1, N]`` or ``[N, N]``."""
    n = lat.shape[0]

    def pick(values, order, filled):
        return jnp.where(filled, jnp.take_along_axis(values, order, axis=1), 0.0)

    # waypoint (the goal)
    qdr, dist = geo.kwikqdrdist_compiled(lat, lon, scenario.goal_lat, scenario.goal_lon)
    drift = jnp.deg2rad(_bound_angle(hdg - qdr))

    # intruders, in the body frame: x = ahead, y = right
    brg, d_nm = geo.kwikqdrdist_compiled(lat[:, None], lon[:, None], t_lat, t_lon)
    order, filled = _nearest_first(d_nm, t_alive & ~jnp.eye(n, dtype=bool), n - 1)
    hdg_rad = jnp.deg2rad(hdg)
    t_hdg_rad = jnp.deg2rad(t_hdg)
    vn = jnp.cos(hdg_rad) * tas
    ve = jnp.sin(hdg_rad) * tas
    vn_r = jnp.cos(t_hdg_rad) * t_tas - vn[:, None]
    ve_r = jnp.sin(t_hdg_rad) * t_tas - ve[:, None]
    own = hdg_rad[:, None]
    dist_m = d_nm * NM2KM * 1000
    rel_rad = jnp.deg2rad(brg - hdg[:, None])
    vx = vn_r * jnp.cos(own) + ve_r * jnp.sin(own)
    vy = -vn_r * jnp.sin(own) + ve_r * jnp.cos(own)
    track = jnp.arctan2(vy, vx)

    # obstacles: the circle around each area
    k = static.obstacle_lat.shape[0]
    o_qdr, o_nm = geo.kwikqdrdist_compiled(
        lat[:, None], lon[:, None], static.obstacle_lat[None, :], static.obstacle_lon[None, :])
    o_valid = jnp.broadcast_to(jnp.arange(k) < static.n_obstacles, (n, k))
    o_order, o_filled = _nearest_first(o_nm, o_valid, k)
    o_bearing = jnp.deg2rad(_bound_angle(hdg[:, None] - o_qdr))
    o_radius = jnp.broadcast_to(static.obstacle_radius, (n, k))

    # sector boundary points, in the order of the boundary
    s_qdr, s_nm = geo.kwikqdrdist_compiled(
        lat[:, None], lon[:, None],
        static.sector_points[None, :, 0], static.sector_points[None, :, 1])
    s_bearing = jnp.deg2rad(_bound_angle(hdg[:, None] - s_qdr))

    return {
        "cos_drift": jnp.cos(drift)[:, None],
        "sin_drift": jnp.sin(drift)[:, None],
        "waypoint_distance": (dist * NM2KM / params.goal_distance_norm)[:, None],
        "airspeed": ((tas - params.spd_mean) / params.spd_std)[:, None],
        "x_r": pick(dist_m * jnp.cos(rel_rad), order, filled) / params.pos_norm,
        "y_r": pick(dist_m * jnp.sin(rel_rad), order, filled) / params.pos_norm,
        "vx_r": pick(vx, order, filled) / params.spd_norm,
        "vy_r": pick(vy, order, filled) / params.spd_norm,
        "cos_track": pick(jnp.cos(track), order, filled),
        "sin_track": pick(jnp.sin(track), order, filled),
        "intruder_distance": pick(d_nm, order, filled) / params.dist_norm,
        "obstacle_distance": pick(o_nm * NM2KM, o_order, o_filled) / params.obstacle_distance_norm,
        "obstacle_cos_bearing": pick(jnp.cos(o_bearing), o_order, o_filled),
        "obstacle_sin_bearing": pick(jnp.sin(o_bearing), o_order, o_filled),
        "obstacle_radius": pick(o_radius, o_order, o_filled) / params.obstacle_radius_norm,
        "sector_point_distance": s_nm * NM2KM / params.sector_distance_norm,
        "sector_point_cos_bearing": jnp.cos(s_bearing),
        "sector_point_sin_bearing": jnp.sin(s_bearing),
        "inside_sector": jnp.where(outside, 0.0, 1.0).astype(lat.dtype)[:, None],
    }
