"""NumPy helpers of the scenario generators of the BlueSky Gym tasks. They run outside ``jit``.

The reference environments draw their scenario from the global ``numpy.random``
functions (``randint``, ``uniform``, ``normal``). ``legacy`` gives an object with
the same functions for a seed or a generator, so a generator of this package
gives the same scenario as the reference environment after ``np.random.seed(seed)``.

Origin: the geometry functions are copies of
``bluesky_gym/envs/common/functions.py`` of BlueSky Gym (MIT License). ``atmos``,
``tas2cas``, ``kwikpos`` and ``creconfs`` are copies of BlueSky 1.1.1
(``tools/aero.py``, ``tools/geo/_geo.py``, ``traffic/traffic.py``; MIT License,
Copyright (c) 2025 TU Delft, see ``LICENSE.MIT``). The operation order is that
of the origin: the results have the same bits.
"""

from math import atan2, cos, degrees, exp, radians, sin, sqrt

import numpy as np

NM = 1852.0            # m
G0 = 9.80665           # m/s2
R_AIR = 287.05287      # J/(kg K)
P0 = 101325.0          # Pa
RHO0 = 1.225           # kg/m3
ASAS_PZR_NM = 5.0      # NM, radius of the protected zone (BlueSky default ``asas_pzr``)
ASAS_PZH = 1000.0 * 0.3048    # m, half height of the protected zone (BlueSky default ``asas_pzh``, 1,000 ft)


def streams(seed=None):
    """Give the random stream of a BlueSky Gym task, for ``legacy``.

    The reference environments draw from the global NumPy functions, and their ``reset(seed)`` does
    not seed them. None: the module ``numpy.random``, thus the global stream, as the reference. A
    seed: a private stream with the values of the global one after ``np.random.seed(seed)``.
    """
    return np.random if seed is None else np.random.RandomState(seed)


def legacy(rng):
    """Give a ``numpy.random.RandomState`` for a seed, a ``RandomState`` or a ``Generator``.

    The module ``numpy.random`` stands for its global stream: it has the same functions.
    A seed gives the values of the global NumPy functions after ``np.random.seed(seed)``.
    A ``Generator`` gives a ``RandomState`` on the same bit generator: the two then
    share one stream.
    """
    if rng is np.random or isinstance(rng, np.random.RandomState):
        return rng
    if isinstance(rng, np.random.Generator):
        return np.random.RandomState(rng.bit_generator)
    return np.random.RandomState(rng)


def new_aircraft(rs, n=1):
    """Take the random values that BlueSky takes when it creates ``n`` aircraft in one call.

    The ADS-B model of BlueSky draws ``np.random.rand(n)`` in each ``Traffic.cre``
    (``traffic/adsbmodel.py``). The values have no effect on the flight, but they
    move the random stream. A generator calls this function at each place where the
    reference environment creates an aircraft.
    """
    rs.rand(n)


# --------------------------------------------------------------------------
# bluesky_gym/envs/common/functions.py
# --------------------------------------------------------------------------
def bound_angle_positive_negative_180(angle_deg):
    if angle_deg > 180:
        return -(360 - angle_deg)
    elif angle_deg < -180:
        return (360 + angle_deg)
    else:
        return angle_deg


def get_point_at_distance(lat1, lon1, d, bearing, R=6371):
    """Give the point at ``d`` km from (lat1, lon1) in the direction ``bearing``. Degrees."""
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    a = np.radians(bearing)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d/R) + np.cos(lat1) * np.sin(d/R) * np.cos(a))
    lon2 = lon1 + np.arctan2(
        np.sin(a) * np.sin(d/R) * np.cos(lat1),
        np.cos(d/R) - np.sin(lat1) * np.sin(lat2)
    )
    return np.degrees(lat2), np.degrees(lon2)


def random_point_on_circle(rs, radius):
    alpha = 2 * np.pi * rs.uniform(0., 1.)
    x = radius * np.cos(alpha)
    y = radius * np.sin(alpha)
    return np.array([x, y])


def sort_points_clockwise(vertices):
    return [vertices[i] for i in np.argsort([np.arctan2(v[1], v[0]) for v in vertices])]


def polygon_area(vertices):
    n = len(vertices)
    area = 0.0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        area += x1 * y2 - y1 * x2
    area = np.abs(area) / 2.0
    return area


def nm_to_latlong(center, point):
    lat = center[0] + (point[0] / 60)
    lon = center[1] + (point[1] / (60 * np.cos(np.radians(center[0]))))
    return np.array([lat, lon])


def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point2 - point1)**2))


def get_hdg(point1, point2):
    lat1, lon1 = np.radians(point1)
    lat2, lon2 = np.radians(point2)
    delta_lon = lon2 - lon1
    x = np.sin(delta_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    hdg = np.degrees(np.arctan2(x, y))
    hdg = (hdg + 360) % 360
    return hdg


def random_polygon(rs, radius, area_min):
    """Give the vertices [NM] of a polygon on a circle, with an area of ``area_min`` or more.

    Mirror of ``_generate_polygon`` of the reference environments: three random
    points on the circle, then one more point until the area is large enough.
    """
    p = [random_point_on_circle(rs, radius) for _ in range(3)]
    p = sort_points_clockwise(p)
    p_area = polygon_area(p)
    while p_area < area_min:
        p.append(random_point_on_circle(rs, radius))
        p = sort_points_clockwise(p)
        p_area = polygon_area(p)
    return p, p_area


def inside(x, y, vertices):
    """Tell if the point (x, y) is inside the polygon ``vertices`` ([V, 2], open ring).

    The crossings test of matplotlib ``Path.contains_points`` (BlueSky
    ``areafilter.checkInside``), as ``hijax_bluesky.polygon.point_in_polygon``.
    """
    v = np.asarray(vertices, dtype=float)
    x0, y0 = v[:, 0], v[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    yflag0 = y0 >= y
    yflag1 = y1 >= y
    hit = ((y1 - y) * (x0 - x1) >= (x1 - x) * (y0 - y1)) == yflag1
    return bool(np.sum((yflag0 != yflag1) & hit) % 2 == 1)


def padded(rows, size, what):
    """Give ``[len(rows), size, ...]`` (padded with the first row value) and the lengths."""
    rows = [np.asarray(r, dtype=float) for r in rows]
    longest = max(len(r) for r in rows)
    if longest > size:
        raise ValueError(f"A {what} has {longest} vertices. The maximum is {size}.")
    out = np.stack([np.concatenate([r, np.repeat(r[:1], size - len(r), axis=0)]) for r in rows])
    return out, np.array([len(r) for r in rows], np.int32)


# --------------------------------------------------------------------------
# bluesky/tools/aero.py (the functions for one value) and bluesky/tools/geo/_geo.py
# --------------------------------------------------------------------------
def atmos(h):
    """Pressure [Pa], density [kg/m3] and temperature [K] of the standard atmosphere at ``h`` [m]."""
    h0 = [0.0, 11000., 20000., 32000., 47000., 51000., 71000., 86852.]
    p0 = [101325., 22631.7009099, 5474.71768857, 867.974468302, 110.898214043, 66.939, 3.9564]
    T0 = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65]
    a = [-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002]
    h = max(0.0, min(float(h), h0[-1]))
    i = 0
    while h > h0[i+1] and i < len(h0) - 2:
        i = i+1
    if a[i] == 0:
        T = T0[i]
        p = p0[i]*exp(-G0/(R_AIR*T)*(h-h0[i]))
        rho = p/(R_AIR*T)
    else:
        T = T0[i] + a[i]*(h-h0[i])
        p = p0[i]*((T/T0[i])**(-G0/(a[i]*R_AIR)))
        rho = p/(R_AIR*T)
    return p, rho, T


def tas2cas(tas, h):
    """True airspeed to calibrated airspeed [m/s], one value."""
    p, rho, T = atmos(h)
    qdyn = p*((1.+rho*tas*tas/(7.*p))**3.5-1.)
    cas = sqrt(7.*P0/RHO0*((qdyn/P0+1.)**(2./7.)-1.))
    cas = -1 * cas if tas < 0 else cas
    return cas


def vcas2tas(cas, h):
    """Calibrated airspeed to true airspeed [m/s]. Mirror of the array function of BlueSky
    (``Traffic.cre`` uses it for the speed of a new aircraft)."""
    T = np.maximum(288.15 - 0.0065 * h, 216.65)
    rhotrop = 1.225 * (T / 288.15)**4.256848030018761
    dhstrat = np.maximum(0., h - 11000.0)
    rho = rhotrop * np.exp(-dhstrat / 6341.552161)
    p = rho * R_AIR * T
    qdyn = P0*((1.+RHO0*cas*cas/(7.*P0))**3.5-1.)
    tas = np.sqrt(7.*p/rho*((1.+qdyn/p)**(2./7.)-1.))
    return np.where(cas < 0, -1*tas, tas)


def kwikpos(latd1, lond1, qdr, dist):
    """Position at ``dist`` [NM] and bearing ``qdr`` [deg] from a point, flat earth."""
    dx = dist*np.sin(np.radians(qdr))
    dy = dist*np.cos(np.radians(qdr))
    dlat = dy/60.
    dlon = dx/(np.maximum(0.01, 60.*np.cos(np.radians(latd1))))
    latd2 = latd1 + dlat
    lond2 = ((lond1 + dlon)+180) % 360-180
    return latd2, lond2


def creconfs(latref, lonref, trkref_deg, gsref, altref, dpsi, dcpa, tlosh):
    """Give ``lat, lon, hdg, cas`` of a new aircraft in conflict with a target aircraft.

    Mirror of ``Traffic.creconfs`` of BlueSky with no speed argument and no wind:
    the new aircraft has the ground speed of the target. For an aircraft with an
    altitude difference give ``altref + dH`` as ``altref``: BlueSky uses the altitude
    only to convert the speed. Its vertical speed: ``conflict_vertical_speed``.

    latref, lonref, trkref_deg, gsref, altref: position [deg], track [deg],
    ground speed [m/s] and altitude [m] of the target. dpsi: angle between the
    two tracks [deg]. dcpa: distance at the closest point of approach [NM].
    tlosh: time to the loss of separation [s]. hdg is in -180 to 180 deg.
    """
    trkref = radians(trkref_deg)
    cpa = dcpa * NM
    pzr = ASAS_PZR_NM * NM
    trk = trkref + radians(dpsi)
    acalt = altref

    # ground speed is the same as that of the target
    gsn, gse = gsref * cos(trk), gsref * sin(trk)

    # horizontal relative velocity vector and its magnitude
    vreln, vrele = gsref * cos(trkref) - gsn, gsref * sin(trkref) - gse
    vrel = sqrt(vreln * vreln + vrele * vrele)
    # relative travel distance to the closest point of approach
    drelcpa = tlosh * vrel + (0 if cpa > pzr else sqrt(pzr * pzr - cpa * cpa))
    # initial distance
    dist = sqrt(drelcpa * drelcpa + cpa * cpa)
    rd = drelcpa / dist
    rx = cpa / dist
    # rotate the relative velocity vector: bearing of the new aircraft
    brn = degrees(atan2(-rx * vreln + rd * vrele,
                        rd * vreln + rx * vrele))

    aclat, aclon = kwikpos(latref, lonref, brn, dist / NM)
    tasn, tase = gsn - 0.0, gse - 0.0
    acspd = tas2cas(sqrt(tasn * tasn + tase * tase), acalt)
    achdg = degrees(atan2(tase, tasn))
    return aclat, aclon, achdg, acspd


def conflict_vertical_speed(vsref, dh, tlosv):
    """Give the vertical speed [m/s] of a new aircraft that ``creconfs`` puts ``dh`` m above the target.

    Mirror of the same line of ``Traffic.creconfs``. vsref: vertical speed of the target [m/s].
    tlosv: time to the vertical loss of separation [s].
    """
    return vsref - np.sign(dh) * (abs(dh) - ASAS_PZH) / tlosv
