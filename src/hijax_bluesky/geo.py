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


# Constants of the compiled BlueSky functions (``_cgeo.cpp:7-9``)
_DEG2RAD = 0.017453292519943295
_RAD2DEG = 57.29577951308232
_M2NM = 0.0005399568034557236
_WGS_A = 6378137.0          # m, major semi-axis of WGS-84
_WGS_B = 6356752.314245     # m, minor semi-axis


def kwikqdrdist_compiled(lata, lona, latb, lonb):
    """Bearing [deg, -180 to 180] and distance [NM] from point a to point b.

    Mirror of the compiled BlueSky function (``bluesky/tools/geo/src_cpp``,
    ``_cgeo.cpp:518-570`` and ``geo.hpp:124-148``). The reference observation
    calls it. It is not :func:`kwikqdrdist`: it converts to radians first and
    its bearing is not put in 0 to 360, so the last bits differ. It does not
    wrap the longitude difference: it is wrong across the 180 deg meridian.
    """
    lat1, lon1 = _DEG2RAD * lata, _DEG2RAD * lona
    lat2, lon2 = _DEG2RAD * latb, _DEG2RAD * lonb
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    cavelat = jnp.cos(0.5 * (lat1 + lat2))
    dangle = jnp.sqrt(dlat * dlat + dlon * dlon * cavelat * cavelat)
    qdr = _RAD2DEG * jnp.arctan2(dlon * cavelat, dlat)
    return qdr, _M2NM * (R_EARTH * dangle)


def _rwgs84(sinlat, coslat):
    """Earth radius [m] of the WGS-84 ellipsoid. Mirror of ``geo.hpp:14-23``."""
    a2 = _WGS_A * _WGS_A
    b2 = _WGS_B * _WGS_B
    a4 = a2 * a2
    b4 = b2 * b2
    sinlat2 = sinlat * sinlat
    coslat2 = coslat * coslat
    return jnp.sqrt((a4 * coslat2 + b4 * sinlat2) / (a2 * coslat2 + b2 * sinlat2))


def qdrdist(latd1, lond1, latd2, lond2):
    """Bearing [deg, -180 to 180] and distance [NM] from point 1 to point 2.

    Mirror of the compiled ``geo.qdrdist`` of BlueSky (``_cgeo.cpp:46-101``,
    ``geo.hpp:25-76``), the function of the route autopilot. BlueSky uses the
    compiled functions after ``bs.init`` (``prefer_compiled = True`` in its
    default settings). The Python function of BlueSky (``_geo.py:64-118``) has
    another distance formula (``arccos``) and gives other last bits.
    It is not the scoring function (:func:`kwikqdrdist`).
    """
    lat1, lon1 = _DEG2RAD * latd1, _DEG2RAD * lond1
    lat2, lon2 = _DEG2RAD * latd2, _DEG2RAD * lond2
    sinlat1, coslat1 = jnp.sin(lat1), jnp.cos(lat1)
    sinlat2, coslat2 = jnp.sin(lat2), jnp.cos(lat2)
    qdr = jnp.arctan2(jnp.sin(lon2 - lon1) * coslat2,
                      sinlat2 * coslat1 - sinlat1 * coslat2 * jnp.cos(lon2 - lon1))
    sindlat2 = jnp.sin(0.5 * (lat2 - lat1))
    sindlon2 = jnp.sin(0.5 * (lon2 - lon1))
    r_same = _rwgs84(jnp.sin(0.5 * (lat1 + lat2)), jnp.cos(0.5 * (lat1 + lat2)))
    den = jnp.abs(lat1) + jnp.abs(lat2)
    r_other = 0.5 * (jnp.abs(lat1) * (_rwgs84(sinlat1, coslat1) + _WGS_A)
                     + jnp.abs(lat2) * (_rwgs84(sinlat2, coslat2) + _WGS_A)) / jnp.where(
                         den > 0, den, 1.0)
    r = jnp.where(lat1 * lat2 >= 0.0, r_same, r_other)
    root = sindlat2 * sindlat2 + coslat1 * coslat2 * sindlon2 * sindlon2
    dist = 2.0 * r * jnp.arctan2(jnp.sqrt(root), jnp.sqrt(1.0 - root))
    return _RAD2DEG * qdr, _M2NM * dist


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
