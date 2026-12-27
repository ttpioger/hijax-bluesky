"""One update of the flight. Mirror of ``Traffic.update`` of BlueSky.

The model is for level flight: constant altitude, no wind, no route (the
autopilot keeps the selected track and the selected speed). The state holds
the vertical values (altitude, vertical speed and their selected values), but
this version has no vertical motion: an update does not change them.
Angles are in degrees, speeds in m/s. All functions are pure and work with
``jit`` and ``vmap``.
"""

from typing import NamedTuple

import jax.numpy as jnp

from . import aero, perf
from .constants import (
    ALTITUDE, BANK_DEFAULT_DEG, D_HEADING, D_SPEED, G0, KTS, MPS2KT, R_EARTH, SIM_DT, TAS_EPS)


class Aircraft(NamedTuple):
    """Kinematic state. Each field is an array with one value per aircraft."""

    lat: jnp.ndarray        # deg
    lon: jnp.ndarray        # deg
    hdg: jnp.ndarray        # deg, 0 to 360. Track and heading are equal (no wind).
    tas: jnp.ndarray        # m/s, true airspeed. The ground speed is equal (no wind).
    cas: jnp.ndarray        # m/s, calibrated airspeed
    ax: jnp.ndarray         # m/s2, acceleration of the last update
    selspd: jnp.ndarray     # m/s CAS, selected speed
    ap_trk: jnp.ndarray     # deg, selected track. Not wrapped: -20 is permitted.
    distflown: jnp.ndarray  # m, since the creation
    alt: jnp.ndarray        # m, altitude
    vs: jnp.ndarray         # m/s, vertical speed, positive up
    selalt: jnp.ndarray     # m, selected altitude
    selvs: jnp.ndarray      # m/s, selected vertical speed


class Aux(NamedTuple):
    """Values of one update that are not in the state."""

    perf: perf.Perf
    ap_tas: jnp.ndarray     # m/s, speed target of the autopilot
    tgt_hdg: jnp.ndarray    # deg, heading target
    tgt_tas: jnp.ndarray    # m/s, speed target after the speed limits


def create(lat, lon, hdg, cas, h=ALTITUDE):
    """Give the state of new aircraft. Mirror of ``Traffic.cre``: the speed is a CAS.

    h: altitude [m], one value or one value per aircraft. The aircraft are in
    level flight: the selected altitude is ``h`` and the vertical speeds are 0.
    """
    lat, lon, hdg, cas = jnp.broadcast_arrays(*(jnp.asarray(v) for v in (lat, lon, hdg, cas)))
    zero = jnp.zeros_like(lat)
    alt = jnp.broadcast_to(jnp.asarray(h, lat.dtype), lat.shape)
    return Aircraft(lat=lat, lon=lon, hdg=hdg, tas=aero.vcas2tas(cas, h), cas=cas, ax=zero,
                    selspd=cas, ap_trk=hdg, distflown=zero, alt=alt, vs=zero, selalt=alt, selvs=zero)


def heading_command(hdg, action, d_heading=D_HEADING):
    """Give the selected track for a heading action in [-1, 1].

    Mirror of ``HeadingAction.execute``: the change starts from the present heading.
    """
    return ((hdg + action * d_heading + 180) % 360) - 180


def speed_command(cas, action, d_speed=D_SPEED):
    """Give the selected speed [m/s CAS] for a speed action in [-1, 1].

    Mirror of ``SpeedAction.execute`` and of the BlueSky command parser. The
    change starts from the present CAS. The action code converts with 1.94384
    and the parser converts back with 0.514444, so the result is the wanted
    speed times 0.9999968. This port keeps that factor.
    """
    text_kts = (cas + action * d_speed / MPS2KT) * MPS2KT
    return text_kts * KTS


def substep(ac, dt=SIM_DT, h=ALTITUDE, params=perf.A320, ground=False, *, phase=None):
    """Fly one update of ``dt`` seconds. Give the new state and the values of this update.

    h: the altitude [m] of the atmosphere and performance values. A Python
    number is one altitude for all aircraft (the values are then computed one
    time, when JAX compiles). None: the altitude of each aircraft (``ac.alt``).
    ground: a Python bool. True: the aircraft are in the flight phase "ground"
    of OpenAP (an altitude of 75 ft or less), see ``perf``.
    """
    if h is None:
        h = ac.alt
    # performance, from the state before the step
    pf = perf.update(ac.tas, ac.ax, h, params, ground, phase=phase)

    # autopilot and pilot: targets
    ap_tas = aero.vcasormach2tas(ac.selspd, h)
    tgt_hdg = ac.ap_trk % 360
    vmin_cas, vmax_cas = perf.cas_limits(params, ground)
    tgt_tas = perf.limit_tas(ap_tas, h, vmin_cas, vmax_cas, params.mmo)

    # airspeed
    delta_spd = tgt_tas - ac.tas
    need_ax = jnp.abs(delta_spd) > jnp.abs(dt * pf.axmax)
    ax = need_ax * jnp.sign(delta_spd) * pf.axmax
    tas = jnp.where(need_ax, ac.tas + ax * dt, tgt_tas)
    cas = aero.vtas2cas(tas, h)

    # heading: a turn with a constant bank angle
    bank = jnp.radians(BANK_DEFAULT_DEG)
    turnrate = jnp.degrees(G0 * jnp.tan(bank) / jnp.maximum(tas, TAS_EPS))
    delhdg = (tgt_hdg - ac.hdg + 180) % 360 - 180
    turning = jnp.abs(delhdg) > jnp.abs(dt * turnrate)
    hdg = jnp.where(turning, ac.hdg + dt * turnrate * jnp.sign(delhdg), tgt_hdg) % 360.0

    # position
    gsnorth = tas * jnp.cos(jnp.radians(hdg))
    gseast = tas * jnp.sin(jnp.radians(hdg))
    lat = ac.lat + jnp.degrees(dt * gsnorth / R_EARTH)
    coslat = jnp.cos(jnp.deg2rad(lat))
    lon = ac.lon + jnp.degrees(dt * gseast / coslat / R_EARTH)
    distflown = ac.distflown + tas * dt

    new = ac._replace(lat=lat, lon=lon, hdg=hdg, tas=tas, cas=cas, ax=ax, distflown=distflown)
    return new, Aux(perf=pf, ap_tas=ap_tas, tgt_hdg=tgt_hdg, tgt_tas=tgt_tas)
