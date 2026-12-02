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


def rwgs84(latd):
    """Earth radius [m] of the WGS-84 ellipsoid at a latitude [deg].

    Mirror of ``bluesky/tools/geo/_geo.py:17-35``.
    """
    lat = jnp.radians(latd)
    a = 6378137.0
    b = 6356752.314245
    coslat = jnp.cos(lat)
    sinlat = jnp.sin(lat)
    an = a * a * coslat
    bn = b * b * sinlat
    ad = a * coslat
    bd = b * sinlat
    return jnp.sqrt((an * an + bn * bn) / (ad * ad + bd * bd))


def qdrdist(latd1, lond1, latd2, lond2):
    """Bearing [deg, -180 to 180] and distance [NM] from point 1 to point 2.

    Mirror of ``geo.qdrdist`` of BlueSky (``_geo.py:64-118``), the function of
    the route autopilot. It is not the scoring function (:func:`kwikqdrdist`).
    The distance is NaN if round-off puts the cosine above 1 (equal points).
    """
    res1 = rwgs84(0.5 * (latd1 + latd2))
    a = 6378137.0
    r1 = rwgs84(latd1)
    r2 = rwgs84(latd2)
    res2 = 0.5 * (jnp.abs(latd1) * (r1 + a) + jnp.abs(latd2) * (r2 + a)) / (
        jnp.maximum(0.000001, jnp.abs(latd1) + jnp.abs(latd2)))
    sw = latd1 * latd2 >= 0.0
    r = sw * res1 + (1 - sw) * res2
    lat1 = jnp.radians(latd1)
    lon1 = jnp.radians(lond1)
    lat2 = jnp.radians(latd2)
    lon2 = jnp.radians(lond2)
    d = r * jnp.arccos(jnp.cos(lat1) * jnp.cos(lat2) * jnp.cos(lon2 - lon1)
                       + jnp.sin(lat1) * jnp.sin(lat2))
    coslat1 = jnp.cos(lat1)
    coslat2 = jnp.cos(lat2)
    qdr = jnp.degrees(jnp.arctan2(jnp.sin(lon2 - lon1) * coslat2,
                                  coslat1 * jnp.sin(lat2)
                                  - jnp.sin(lat1) * coslat2 * jnp.cos(lon2 - lon1)))
    return qdr, d / NM


def degto180(angle):
    """Put an angle [deg] in -180 to 180. Mirror of ``bluesky/tools/misc.py:194``."""
    return (angle + 180.0) % 360 - 180.0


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
