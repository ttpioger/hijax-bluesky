"""Performance of the aircraft. Mirror of the OpenAP model of BlueSky.

Only the parts that act at one constant altitude below 10,000 ft are here:
speed limits, drag, maximum thrust, maximum acceleration and fuel flow.
BlueSky computes these values one time per second, from the state before
the kinematics step (``PerfOAP.update``, hook ``preupdate``).

Origin and license: drag and fuel flow are the formulas of OpenAP 2.5.0
(GNU LGPL v3). The other parts are a port of BlueSky 1.1.1 (MIT License,
Copyright (c) 2025 TU Delft, see ``LICENSE.MIT``).
"""

from typing import NamedTuple

import jax.numpy as jnp

from . import aero
from .constants import (
    A320_CD0_CLEAN, A320_ENGNUM, A320_ENGTHRMAX, A320_FF_COEFF_A, A320_FF_COEFF_B,
    A320_FF_COEFF_C, A320_K_CLEAN, A320_MASS, A320_MMO, A320_SREF, A320_VMAX_CAS,
    A320_VMIN_CAS, AXMAX_MIN, FT, G0)


class PerfParams(NamedTuple):
    """Constants of one aircraft type. A field can be a scalar or an array per aircraft."""

    mass: float = A320_MASS            # kg
    sref: float = A320_SREF            # m2
    engnum: float = A320_ENGNUM
    engthrmax: float = A320_ENGTHRMAX  # N, one engine
    cd0: float = A320_CD0_CLEAN
    k: float = A320_K_CLEAN
    ff_a: float = A320_FF_COEFF_A
    ff_b: float = A320_FF_COEFF_B
    ff_c: float = A320_FF_COEFF_C
    vmin_cas: float = A320_VMIN_CAS    # m/s
    vmax_cas: float = A320_VMAX_CAS    # m/s
    mmo: float = A320_MMO


A320 = PerfParams()


class Perf(NamedTuple):
    """Performance values of one second."""

    drag: jnp.ndarray        # N
    max_thrust: jnp.ndarray  # N
    thrust: jnp.ndarray      # N, net thrust for the acceleration of the last second
    fuelflow: jnp.ndarray    # kg/s, negative when the aircraft slows down fast
    axmax: jnp.ndarray       # m/s2, maximum acceleration and deceleration


def limit_tas(intent_tas, h, vmin_cas=A320_VMIN_CAS, vmax_cas=A320_VMAX_CAS, mmo=A320_MMO):
    """Give the permitted true airspeed for a target true airspeed.

    Mirror of ``PerfOAP.limits`` (speed part): the calibrated airspeed stays
    between ``vmin_cas`` and ``vmax_cas``, and the Mach number stays below ``mmo``.
    """
    intent_cas = aero.vtas2cas(intent_tas, h)
    allow_cas = jnp.where(intent_cas < vmin_cas, vmin_cas, intent_cas)
    allow_cas = jnp.where(intent_cas > vmax_cas, vmax_cas, allow_cas)
    allow_tas = aero.vcas2tas(allow_cas, h)
    return jnp.where(aero.vtas2mach(allow_tas, h) > mmo, aero.vmach2tas(mmo, h), allow_tas)


def drag(tas, h, params=A320):
    """Drag [N] in level flight, clean configuration."""
    _, rho, _ = aero.vatmos(h)
    rhovs = 0.5 * rho * tas ** 2 * params.sref
    cl = params.mass * G0 / rhovs
    return rhovs * (params.cd0 + params.k * cl ** 2)


def max_thrust_ratio(tas, h, thr0):
    """Maximum thrust divided by the maximum static thrust ``thr0`` [N].

    Mirror of ``thrust.inflight`` of BlueSky for level flight (vertical speed 0)
    at an altitude below 10,000 ft (segment 1 of the model).
    """
    v = jnp.where(tas < 10, 10, tas)
    vcas = aero.vtas2cas(v, h)
    p, _, _ = aero.vatmos(h)
    p10, _, _ = aero.vatmos(10000 * FT)
    p35, _, _ = aero.vatmos(35000 * FT)

    f35 = (200 + 0.2 * thr0 / 4.448) * 4.448   # thrust at the top of climb
    vcas_ref = aero.vtas2cas(aero.vmach2tas(0.8, 35000 * FT), 35000 * FT)
    vratio = vcas / vcas_ref

    a = vratio ** (-0.1)
    n = 0.8633                                  # at vertical speed 0
    f10 = f35 * a * (p10 / p35) ** (-0.355 * vratio + n)
    m = -1.2043e-1 * vratio + 4.7379e-1         # at vertical speed 0
    ratio = m * (p / p35) + (f10 / f35 - m * (p10 / p35))
    return ratio * f35 / thr0


def update(tas, ax, h, params=A320):
    """Give the performance values of one second.

    ``tas`` and ``ax`` are the values before the kinematics step of this second.
    Mirror of ``PerfOAP.update`` and ``PerfOAP.calc_axmax``.
    """
    thr0 = params.engnum * params.engthrmax
    d = drag(tas, h, params)
    max_thrust = max_thrust_ratio(tas, h, thr0) * params.engnum * params.engthrmax
    thrust = d + params.mass * ax
    tr = thrust / (params.engnum * params.engthrmax)
    fuelflow = params.engnum * (params.ff_a * tr ** 2 + params.ff_b * tr + params.ff_c)
    axmax = (max_thrust - d) / params.mass
    axmax = jnp.where(axmax < AXMAX_MIN, AXMAX_MIN, axmax)
    return Perf(d, max_thrust, thrust, fuelflow, axmax)
