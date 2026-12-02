"""The default reward of the reference environment. Optional; an example.

Mirror of ``CompetitionZooEnv._get_reward`` (``competition.py:340-361``).
"""

from typing import NamedTuple

import jax.numpy as jnp

from .. import geo


class RewardWeights(NamedTuple):
    reach: float = 1.0
    drift: float = -0.01            # per radian of heading error to the goal
    intrusion: float = -1.0         # per second and per intruder
    restricted_area: float = -1.0   # per second
    sector_exit: float = -1.0       # per second outside the sector


def base_reward(state, scenario, events, weights=RewardWeights()):
    """Give the reward of one decision, one value per aircraft.

    state: the state after the decision. The value is valid only for an
    aircraft that was alive at the start of the decision. For an aircraft that
    reached its goal, the drift is that of the second of the capture.
    """
    ac = state.ac
    qdr, _ = geo.kwikqdrdist(ac.lat, ac.lon, scenario.goal_lat, scenario.goal_lon)
    a = ac.hdg - qdr
    a = jnp.where(a > 180, -(360 - a), jnp.where(a < -180, 360 + a, a))
    drift = jnp.abs(jnp.deg2rad(a))
    return (weights.reach * events.reached
            + weights.drift * drift
            + weights.intrusion * events.intrusion_time
            + weights.restricted_area * events.area_time
            + weights.sector_exit * events.outside_time)
