"""Distance, bearing and a flat local frame."""

import jax.numpy as jnp

from .constants import NM, NM2KM, R_EARTH


def kwikqdrdist(lata, lona, latb, lonb):
    """Bearing [deg, 0 to 360] and distance [NM] from point a to point b.

    Mirror of ``core/tools.py`` of the reference repo (the scoring function).
    Inputs are in degrees.
    """
    dlat = jnp.radians(latb - lata)
    dlon = jnp.radians(((lonb - lona) + 180) % 360 - 180)
    cavelat = jnp.cos(jnp.radians(lata + latb) * 0.5)
    dangle = jnp.sqrt(dlat * dlat + dlon * dlon * cavelat * cavelat)
    dist = R_EARTH * dangle / NM
    qdr = jnp.degrees(jnp.arctan2(dlon * cavelat, dlat)) % 360.0
    return qdr, dist


def latlon_to_xy_km(lat, lon, ref_lat, ref_lon):
    """Flat local frame for user code (a lidar, a plot). x = east, y = north, in km.

    This is the frame of the scenario generator (1 degree of latitude = 60 NM).
    The simulator does not use it; BlueSky integrates in lat / lon.
    """
    y = (lat - ref_lat) * 60.0 * NM2KM
    x = (lon - ref_lon) * 60.0 * jnp.cos(jnp.radians(ref_lat)) * NM2KM
    return x, y


def xy_km_to_latlon(x, y, ref_lat, ref_lon):
    """Inverse of :func:`latlon_to_xy_km`."""
    lat = ref_lat + y / (60.0 * NM2KM)
    lon = ref_lon + x / (60.0 * NM2KM * jnp.cos(jnp.radians(ref_lat)))
    return lat, lon
