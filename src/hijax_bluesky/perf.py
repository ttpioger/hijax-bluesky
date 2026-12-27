"""Performance of the aircraft. Mirror of the OpenAP model of BlueSky.

Only the parts that act at one constant altitude below 10,000 ft are here:
speed limits, drag, maximum thrust, maximum acceleration and fuel flow.
BlueSky computes these values one time per update, from the state before
the kinematics step (``PerfOAP.update``, hook ``preupdate``).

Two flight phases of OpenAP are here. The argument ``ground`` (a Python bool)
selects the phase:

- False: phase "unknown" (NA), level flight above 75 ft: en-route speed
  limits, clean drag polar, thrust model of the flight.
- True: phase "ground" (GD), an altitude of 75 ft or less: the speed is between
  0 and ``vmaxic``, the drag polar is that of the take-off with the landing
  gear, the thrust is the take-off thrust and the maximum acceleration is
  2 m/s2. BlueSky Gym has environments that fly at 0 m, thus in this phase.

Origin and license: drag and fuel flow are the formulas of OpenAP 2.5.0
(GNU LGPL v3). The other parts are a port of BlueSky 1.1.1 (MIT License,
Copyright (c) 2025 TU Delft, see ``LICENSE.MIT``).
"""

import math
from numbers import Real
from typing import NamedTuple

import jax.numpy as jnp

from . import aero
from .constants import (
    A320_CD0_CLEAN, A320_CD0_TO, A320_DELTA_CD_GEAR, A320_ENGBPR, A320_ENGNUM, A320_ENGTHRMAX,
    A320_FF_COEFF_A, A320_FF_COEFF_B, A320_FF_COEFF_C, A320_K_CLEAN, A320_K_TO, A320_MASS,
    A320_MMO, A320_SREF, A320_VMAX_CAS, A320_VMAXIC, A320_VMIN_CAS, AXMAX_GROUND, AXMAX_MIN, FT,
    G0, P0)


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
    engbpr: float = A320_ENGBPR        # bypass ratio of the engine
    vmaxic: float = A320_VMAXIC        # m/s CAS, maximum speed on the ground
    cd0_to: float = A320_CD0_TO        # drag polar of the take-off
    k_to: float = A320_K_TO
    delta_cd_gear: float = A320_DELTA_CD_GEAR


A320 = PerfParams()

# OpenAP flight-phase number of ``phase.py``. It is a Python static choice,
# not an array and not a field of an old parameter tuple.
CR = 4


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


def cas_limits(params=A320, ground=False):
    """Give the lowest and the highest calibrated airspeed [m/s] of the flight phase."""
    return (0.0, params.vmaxic) if ground else (params.vmin_cas, params.vmax_cas)


def drag(tas, h, params=A320, ground=False):
    """Drag [N] in level flight. Clean configuration, or take-off with gear on the ground."""
    cd0, k = ((params.cd0_to + params.delta_cd_gear, params.k_to) if ground
              else (params.cd0, params.k))
    _, rho, _ = aero.vatmos(h)
    rhovs = 0.5 * rho * tas ** 2 * params.sref
    cl = params.mass * G0 / rhovs
    return rhovs * (cd0 + k * cl ** 2)


def takeoff_thrust_ratio(tas, h, bpr):
    """Maximum thrust on the ground divided by the maximum static thrust.

    Mirror of ``thrust.tr_takeoff`` of BlueSky. bpr: bypass ratio of the engine.
    """
    g0 = 0.0606 * bpr + 0.6337
    sqrt = math.sqrt if isinstance(bpr, (int, float)) else jnp.sqrt   # a Python number stays one
    mach = aero.vtas2mach(tas, h)
    p, _, _ = aero.vatmos(h)
    pp = p / P0
    # a power with a float exponent: the same function as NumPy uses for ``** 3``
    a = -0.4327 * pp ** 2 + 1.3855 * pp + 0.0472
    z = 0.9106 * pp ** 3.0 - 1.7736 * pp ** 2 + 1.8697 * pp
    x = 0.1377 * pp ** 3.0 - 0.4374 * pp ** 2 + 1.3003 * pp
    return (a
            - 0.377 * (1 + bpr) / sqrt((1 + 0.82 * bpr) * g0) * z * mach
            + (0.23 + 0.19 * sqrt(bpr)) * x * mach ** 2)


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


def cruise_max_thrust_ratio(tas, h, thr0):
    """Maximum-thrust ratio of OpenAP segment 2, for level CR flight.

    This is the ``ratio_seg2`` branch of ``thrust.inflight``: 10,000 ft < h <=
    35,000 ft, with zero vertical speed. The caller selects it statically with
    ``phase=CR``; no altitude-dependent branch is hidden in the JAX program.
    """
    v = jnp.where(tas < 10, 10, tas)
    vcas = aero.vtas2cas(v, h)
    p, _, _ = aero.vatmos(h)
    p35, _, _ = aero.vatmos(35000 * FT)
    f35 = (200 + 0.2 * thr0 / 4.448) * 4.448
    vcas_ref = aero.vtas2cas(aero.vmach2tas(0.8, 35000 * FT), 35000 * FT)
    vratio = vcas / vcas_ref
    a = vratio ** (-0.1)
    n = 0.8633
    ratio = a * (p / p35) ** (-0.355 * vratio + n)
    return ratio * f35 / thr0


def check_phase(phase, h):
    """Check a static phase against a Python scalar altitude, outside ``jit``.

    Array altitudes are rejected: runtime altitude is P5, so this static check
    cannot validate one.
    """
    if phase != CR:
        raise ValueError(f"phase is {phase}. This port implements only CR ({CR}) as an explicit phase.")
    if not isinstance(h, Real):
        raise ValueError("CR segment 2 needs a Python scalar altitude; array altitudes are not supported (P5).")
    if not 10000 * FT < h <= 35000 * FT:
        raise ValueError(f"CR segment 2 needs an altitude above 10,000 ft and at most 35,000 ft; h is {h} m.")


def update(tas, ax, h, params=A320, ground=False, *, phase=None):
    """Give the performance values of one update.

    ``tas`` and ``ax`` are the values before the kinematics step of this update.
    Mirror of ``PerfOAP.update`` and ``PerfOAP.calc_axmax``.
    """
    thr0 = params.engnum * params.engthrmax
    d = drag(tas, h, params, ground)
    if phase is not None:
        if ground or phase != CR:
            raise ValueError(f"phase {phase} cannot be combined with ground={ground}.")
        check_phase(phase, h)
        ratio = cruise_max_thrust_ratio(tas, h, thr0)
    else:
        ratio = (takeoff_thrust_ratio(tas, h, params.engbpr) if ground
                 else max_thrust_ratio(tas, h, thr0))
    max_thrust = ratio * params.engnum * params.engthrmax
    thrust = d + params.mass * ax
    tr = thrust / (params.engnum * params.engthrmax)
    fuelflow = params.engnum * (params.ff_a * tr ** 2 + params.ff_b * tr + params.ff_c)
    axmax = jnp.full_like(d, AXMAX_GROUND) if ground else (max_thrust - d) / params.mass
    axmax = jnp.where(axmax < AXMAX_MIN, AXMAX_MIN, axmax)
    return Perf(d, max_thrust, thrust, fuelflow, axmax)
