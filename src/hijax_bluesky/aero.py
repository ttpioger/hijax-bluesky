"""Atmosphere and speed conversions. Mirror of ``bluesky/tools/aero.py``.

Speeds are in m/s, altitudes in m. All functions are pure and work with
``jit`` and ``vmap``.
"""

import jax.numpy as jnp
from jax import lax

from .constants import CASMACH_THRESHOLD, GAMMA, P0, R_AIR, RHO0, T_STRAT


def divide(x, c):
    """Give ``x / c`` for a constant ``c``, with a real division in ``jit`` too.

    XLA changes a division by a constant into a multiplication with ``1 / c``, and the last bit can
    change. Then 3048 m is not 10,000 ft. The barrier hides the constant. Use this function where a
    comparison or a rounding follows the division.
    """
    x = jnp.asarray(x)
    return x / lax.optimization_barrier(jnp.asarray(c, x.dtype))


def vtemp(h):
    """Temperature [K] at altitude ``h``."""
    return jnp.maximum(288.15 - 0.0065 * h, T_STRAT)


def vatmos(h):
    """Pressure [Pa], density [kg/m3] and temperature [K] at altitude ``h``."""
    temp = vtemp(h)
    rhotrop = 1.225 * (temp / 288.15) ** 4.256848030018761
    dhstrat = jnp.maximum(0.0, h - 11000.0)
    rho = rhotrop * jnp.exp(-dhstrat / 6341.552161)
    p = rho * R_AIR * temp
    return p, rho, temp


def vvsound(h):
    """Speed of sound [m/s] at altitude ``h``."""
    return jnp.sqrt(GAMMA * R_AIR * vtemp(h))


def vtas2mach(tas, h):
    return tas / vvsound(h)


def vmach2tas(mach, h):
    return mach * vvsound(h)


def vcas2tas(cas, h):
    """Calibrated airspeed to true airspeed."""
    p, rho, _ = vatmos(h)
    qdyn = P0 * ((1.0 + RHO0 * cas * cas / (7.0 * P0)) ** 3.5 - 1.0)
    tas = jnp.sqrt(7.0 * p / rho * ((1.0 + qdyn / p) ** (2.0 / 7.0) - 1.0))
    return jnp.where(cas < 0, -1 * tas, tas)


def vtas2cas(tas, h):
    """True airspeed to calibrated airspeed."""
    p, rho, _ = vatmos(h)
    qdyn = p * ((1.0 + rho * tas * tas / (7.0 * p)) ** 3.5 - 1.0)
    cas = jnp.sqrt(7.0 * P0 / RHO0 * ((qdyn / P0 + 1.0) ** (2.0 / 7.0) - 1.0))
    return jnp.where(tas < 0, -1 * cas, cas)


def vcasormach2tas(spd, h, casmach_thr=CASMACH_THRESHOLD):
    """Selected speed to true airspeed.

    BlueSky reads a value between 0.1 and the threshold as a Mach number.
    It reads all other values as a calibrated airspeed.
    """
    ismach = jnp.logical_and(spd > 0.1, spd < casmach_thr)
    return jnp.where(ismach, vmach2tas(spd, h), vcas2tas(spd, h))
