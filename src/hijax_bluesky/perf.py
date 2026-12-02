"""Performance limits of the aircraft. Mirror of the OpenAP model of BlueSky.

Only the parts that act at one constant altitude are here.
"""

import jax.numpy as jnp

from . import aero
from .constants import A320_MMO, A320_VMAX_CAS, A320_VMIN_CAS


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
