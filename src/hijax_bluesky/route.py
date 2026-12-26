"""Route following of the intruders. Mirror of the LNAV mode of BlueSky.

Reference: ``bluesky/traffic/autopilot.py:109-316`` (waypoint switch),
``activewpdata.py:78-175`` (switch rule, turn distance) and
``route.py:1027-1124`` (``direct``), ``:1234-1319`` (``getnextwp``).

The port covers what the competition environment uses: fly-by waypoints with
the default bank angle, no altitude, no speed and no time constraint. Thus
the route changes only the selected track (``ap_trk``).

A route is the list of the waypoints after the spawn point. The aircraft
flies to the active waypoint. It goes to the next waypoint when it is nearer
than the turn distance, or when it passed the waypoint. At the last waypoint
the route mode goes off and the aircraft keeps its track.
"""

from typing import NamedTuple

import jax.numpy as jnp

from . import geo
from .constants import BANK_DEFAULT_DEG, G0, NM


class Lnav(NamedTuple):
    """Route state. Each field is an array with one value per aircraft."""

    on: jnp.ndarray        # bool, the aircraft follows its route (``swlnav``)
    iwp: jnp.ndarray       # int, index of the active waypoint in the route
    wp_lat: jnp.ndarray    # deg, active waypoint. 0 for an aircraft with no route
    wp_lon: jnp.ndarray    # deg
    legdir: jnp.ndarray    # deg, bearing to the active waypoint when it became active
    turndist: jnp.ndarray  # m, the switch distance of the active waypoint
    last: jnp.ndarray      # bool, BlueSky flag ``swlastwp``


def turn_distance(tas, qdr, next_qdr):
    """Distance [m] before a fly-by waypoint at which the turn starts.

    Mirror of ``ActiveWaypoint.calcturn`` for the default case (bank 25 deg).
    """
    turnrad = tas ** 2 / (G0 * jnp.tan(jnp.deg2rad(BANK_DEFAULT_DEG)))
    return jnp.abs(turnrad * jnp.tan(jnp.radians(
        0.5 * jnp.abs(geo.degto180(qdr % 360.0 - next_qdr % 360.0)))))


def _pick(table, index):
    """Give ``table[i, index[i]]``. The index is clipped to the table."""
    index = jnp.clip(index, 0, table.shape[-1] - 1)
    return jnp.take_along_axis(table, index[:, None], axis=-1)[:, 0]


def _activate(lat, lon, tas, iwp, scenario):
    """Values of ``direct`` and of the switch: waypoint ``iwp`` becomes active."""
    wp_lat = _pick(scenario.route_lat, iwp)
    wp_lon = _pick(scenario.route_lon, iwp)
    qdr, _ = geo.qdrdist(lat, lon, wp_lat, wp_lon)
    next_qdr, _ = geo.qdrdist(wp_lat, wp_lon, _pick(scenario.route_lat, iwp + 1),
                              _pick(scenario.route_lon, iwp + 1))
    # with no next leg, BlueSky uses the bearing of this leg: the turn distance is 0
    next_qdr = jnp.where(iwp < scenario.route_nwp - 1, next_qdr, qdr)
    return wp_lat, wp_lon, qdr, turn_distance(tas, qdr, next_qdr)


def init(ac, scenario):
    """Give the route state after the ``ADDWPT`` commands of the reset.

    BlueSky runs these commands at the start of the first second, before the
    flight update. The aircraft did not move, so the result is the same.
    The flag ``last`` starts False also for a route of one waypoint (as BlueSky).
    """
    n = ac.lat.shape[0]
    zero = jnp.zeros_like(ac.lat)
    iwp = jnp.zeros(n, jnp.int32)
    off = Lnav(on=jnp.zeros(n, bool), iwp=iwp, wp_lat=zero, wp_lon=zero, legdir=zero - 999.0,
               turndist=zero + 1.0, last=jnp.zeros(n, bool))
    if scenario.route_lat.shape[-1] == 0:
        return off
    has = jnp.asarray(scenario.ac_mask, bool) & (scenario.route_nwp > 0)
    wp_lat, wp_lon, qdr, turndist = _activate(ac.lat, ac.lon, ac.tas, iwp, scenario)
    return Lnav(on=has, iwp=iwp, wp_lat=jnp.where(has, wp_lat, off.wp_lat),
                wp_lon=jnp.where(has, wp_lon, off.wp_lon), legdir=jnp.where(has, qdr, off.legdir),
                turndist=jnp.where(has, turndist, off.turndist), last=off.last)


def update(lnav, ac, scenario):
    """Route logic of one simulator update. Give the new route state and the selected track.

    Uses the aircraft state before the flight of this update.
    An aircraft switches at most one waypoint per update (as BlueSky).
    """
    if scenario.route_lat.shape[-1] == 0:
        return lnav, ac.ap_trk
    qdr, dist_nm = geo.qdrdist(ac.lat, ac.lon, lnav.wp_lat, lnav.wp_lon)
    dist = dist_nm * NM

    # switch rule (``ActiveWaypoint.reached``). Track = heading, ground speed = TAS.
    close2wp = dist / jnp.maximum(0.0001, jnp.abs(ac.tas)) < 4.0
    tooclose2turn = close2wp & (jnp.abs(geo.degto180(ac.hdg % 360.0 - qdr % 360.0)) > 90.0)
    awayorpassed = tooclose2turn | (jnp.abs(geo.degto180(qdr - lnav.legdir)) > 90.0)
    reached = lnav.on & (awayorpassed | (dist < lnav.turndist))

    # ``wppassingcheck``: the flag ``last`` ends the route; else get the next waypoint
    switch = reached & ~lnav.last
    more = lnav.iwp < scenario.route_nwp - 1
    iwp = jnp.where(switch & more, lnav.iwp + 1, lnav.iwp)
    wp_lat, wp_lon, new_qdr, turndist = _activate(ac.lat, ac.lon, ac.tas, iwp, scenario)
    new = Lnav(
        on=lnav.on & ~(reached & lnav.last) & ~(switch & ~more),
        iwp=iwp,
        wp_lat=jnp.where(switch, wp_lat, lnav.wp_lat),
        wp_lon=jnp.where(switch, wp_lon, lnav.wp_lon),
        legdir=jnp.where(switch, new_qdr, lnav.legdir),
        turndist=jnp.where(switch, turndist, lnav.turndist),
        last=jnp.where(switch, iwp == scenario.route_nwp - 1, lnav.last),
    )
    qdr2wp = jnp.where(switch, new_qdr, qdr) % 360.0
    return new, jnp.where(new.on, qdr2wp, ac.ap_trk)
