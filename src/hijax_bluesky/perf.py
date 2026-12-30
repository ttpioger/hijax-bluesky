"""Performance of the aircraft. Mirror of the OpenAP model of BlueSky.

The parts are the speed limits, drag, maximum thrust, maximum acceleration and
fuel flow.
BlueSky computes these values one time per update, from the state before
the kinematics step (``PerfOAP.update``, hook ``preupdate``).

There are two sets of functions. ``update`` and ``cas_limits`` are for level
flight: the flight phase of OpenAP is a static choice. ``update_vertical`` and
the functions with an argument ``phase`` are for climb and descent: each aircraft
has its own altitude, vertical speed and phase, all three arrays.

Level flight: the argument ``ground`` (a Python bool) selects the phase:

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
    A320_CD0_LD, A320_FF_COEFF_A, A320_FF_COEFF_B, A320_FF_COEFF_C, A320_HMAX, A320_K_CLEAN,
    A320_K_LD, A320_K_TO, A320_MASS, A320_MMO, A320_SREF, A320_VMAX_CAS, A320_VMAXAP_CAS,
    A320_VMAXIC, A320_VMIN_CAS, A320_VMINAP_CAS, A320_VMINTO, A320_VSMAX, AXMAX_GROUND, AXMAX_MIN,
    FPM, FT, G0, P0, VS_DEFAULT)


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

# OpenAP flight-phase numbers of ``phase.py``: unknown, ground, initial climb, climb, cruise,
# descent, approach. In ``update`` the phase is a Python static choice, in the functions for
# vertical motion it is an integer array.
NA, GD, IC, CL, CR, DE, AP = range(7)


class VerticalParams(NamedTuple):
    """More constants of one aircraft type, for climb and descent."""

    vmin_ap: float = A320_VMINAP_CAS   # m/s CAS, approach
    vmax_ap: float = A320_VMAXAP_CAS
    cd0_ld: float = A320_CD0_LD        # drag polar of the landing
    k_ld: float = A320_K_LD
    vminto: float = A320_VMINTO        # m/s TAS, no climb from the ground below this speed
    vsmax: float = A320_VSMAX          # m/s, maximum climb rate
    hmax: float = A320_HMAX            # m, ceiling
    vs_default: float = VS_DEFAULT     # m/s, vertical speed of the autopilot


A320_VERTICAL = VerticalParams()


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


# --------------------------------------------------------------------------
# climb and descent: the flight phase is an array
# --------------------------------------------------------------------------
def climb_rate(vs):
    """Give the vertical speed in ft/min. The phase limits and the thrust use the same value."""
    return aero.divide(vs, FPM)


def flight_phase(h, roc):
    """Give the OpenAP flight phase of each aircraft (an integer array).

    Mirror of ``phase.get_fixwing``. h: altitude [m]. roc: ``climb_rate(vs)`` [ft/min]. The limits
    are inclusive on both sides, and a later rule replaces an earlier one.
    """
    alt = aero.divide(h, FT)
    low, middle, high = (alt >= 75) & (alt <= 1000), alt >= 1000, alt >= 10000
    climb, descent = roc >= 150, roc <= -150
    phase = jnp.full(jnp.broadcast_shapes(alt.shape, roc.shape), NA, jnp.int32)
    for rule, number in ((alt <= 75, GD), (low & climb, IC), (low & descent, AP), (middle & climb, CL),
                         (middle & descent, DE), (high & (roc <= 150) & (roc >= -150), CR)):
        phase = jnp.where(rule, number, phase)
    return phase


def phase_cas_limits(phase, params=A320, vertical=A320_VERTICAL):
    """Give the lowest and the highest calibrated airspeed [m/s] of each flight phase.

    Mirror of ``OpenAP._construct_v_limits``. The initial climb has the en-route limits: BlueSky
    replaces its own values (``(phase >= CL) | (phase <= DE)`` is always true).
    """
    vmin = jnp.where(phase == AP, vertical.vmin_ap, params.vmin_cas)
    vmax = jnp.where(phase == AP, vertical.vmax_ap, params.vmax_cas)
    return jnp.where(phase == GD, 0.0, vmin), jnp.where(phase == GD, params.vmaxic, vmax)


def phase_drag(tas, h, phase, params=A320, vertical=A320_VERTICAL):
    """Drag [N]. The phase selects the drag polar: take-off (with gear on the ground), landing or clean."""
    takeoff = (phase == GD) | (phase == IC)
    cd0 = jnp.where(phase == GD, params.cd0_to + params.delta_cd_gear, params.cd0)
    cd0 = jnp.where(phase == IC, params.cd0_to, cd0)
    cd0 = jnp.where(phase == AP, vertical.cd0_ld, cd0)
    k = jnp.where(takeoff, params.k_to, jnp.where(phase == AP, vertical.k_ld, params.k))
    _, rho, _ = aero.vatmos(h)
    rhovs = 0.5 * rho * tas ** 2 * params.sref
    cl = params.mass * G0 / rhovs
    return rhovs * (cd0 + k * cl ** 2)


def inflight_thrust_ratio(tas, h, roc, thr0):
    """Maximum thrust in flight divided by the maximum static thrust ``thr0`` [N].

    Mirror of ``thrust.inflight`` with its three altitude segments. roc: ``climb_rate(vs)``. The
    segment limits are strict (``h > 10000 ft``), those of the flight phase are not.
    """
    roc = jnp.abs(roc)
    v = jnp.where(tas < 10, 10, tas)
    mach = aero.vtas2mach(v, h)
    vcas = aero.vtas2cas(v, h)
    p, _, _ = aero.vatmos(h)
    p10, _, _ = aero.vatmos(10000 * FT)
    p35, _, _ = aero.vatmos(35000 * FT)

    f35 = (200 + 0.2 * thr0 / 4.448) * 4.448    # thrust at the top of climb
    vcas_ref = aero.vtas2cas(aero.vmach2tas(0.8, 35000 * FT), 35000 * FT)
    vratio, mratio = vcas / vcas_ref, mach / 0.8

    # segment 3: above 35,000 ft
    d = -0.4204 * mratio + 1.0824
    ratio3 = d * jnp.log(p / p35) + mratio ** (-0.11)
    # segment 2: above 10,000 ft
    a = vratio ** (-0.1)
    n = 2.667e-05 * roc + 0.8633
    ratio2 = a * (p / p35) ** (-0.355 * vratio + n)
    # segment 1
    f10 = f35 * a * (p10 / p35) ** (-0.355 * vratio + n)
    m = -1.2043e-1 * vratio - 8.8889e-9 * roc ** 2 + 2.4444e-5 * roc + 4.7379e-1
    ratio1 = m * (p / p35) + (f10 / f35 - m * (p10 / p35))

    ratio = jnp.where(h > 35000 * FT, ratio3, jnp.where(h > 10000 * FT, ratio2, ratio1))
    return ratio * f35 / thr0


def update_vertical(tas, vs, ax, h, params=A320, vertical=A320_VERTICAL):
    """Give the performance values of one update and the flight phase of each aircraft.

    All arguments are the values before the kinematics step. Mirror of ``OpenAP.update`` and
    ``OpenAP.calc_axmax``. ``update`` is the version for level flight in one static phase.
    """
    roc = climb_rate(vs)
    phase = flight_phase(h, roc)
    thr0 = params.engnum * params.engthrmax
    d = phase_drag(tas, h, phase, params, vertical)
    ratio = jnp.where(phase == GD, takeoff_thrust_ratio(tas, h, params.engbpr),
                      inflight_thrust_ratio(tas, h, roc, thr0))
    max_thrust = ratio * params.engnum * params.engthrmax
    thrust = d + params.mass * ax
    tr = thrust / (params.engnum * params.engthrmax)
    fuelflow = params.engnum * (params.ff_a * tr ** 2 + params.ff_b * tr + params.ff_c)
    axmax = jnp.where(phase == GD, AXMAX_GROUND, (max_thrust - d) / params.mass)
    axmax = jnp.where(axmax < AXMAX_MIN, AXMAX_MIN, axmax)
    return Perf(d, max_thrust, thrust, fuelflow, axmax), phase


def limit_altitude(intent_h, vertical=A320_VERTICAL):
    """Give the permitted target altitude [m]: at most the ceiling."""
    return jnp.where(intent_h > vertical.hmax, vertical.hmax, intent_h)


def limit_vs(intent_vs, tas, ax, axmax, phase, vertical=A320_VERTICAL):
    """Give the permitted size of the vertical speed [m/s] for a target ``intent_vs`` of 0 or more.

    Mirror of ``OpenAP.limits`` (vertical part). ax: the acceleration of the update before. axmax:
    the value of this update. tas: the airspeed before the step. The result is negative when ``ax``
    is larger than ``axmax`` and the target is above ``vsmax``. The limit for a descent of BlueSky
    is not here: it never acts, because BlueSky gives the absolute value to this function.
    """
    with_acc = (1 - ax / axmax) * vertical.vsmax
    allow = jnp.where((intent_vs > 0) & (intent_vs > vertical.vsmax), with_acc, intent_vs)
    return jnp.where((phase == GD) & (tas < vertical.vminto), 0.0, allow)
