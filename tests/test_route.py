"""Checks of the route code that need no BlueSky record of a full episode."""

import jax
import jax.numpy as jnp
import numpy as np

from hijax_bluesky import env, geo, route, scenario_np
from hijax_bluesky.scenario_gen import AgentSpec, Route, Scenario
from replay import scenario_of


def _np_rwgs84(latd):
    lat = np.radians(latd)
    a, b = 6378137.0, 6356752.314245
    an, bn, ad, bd = a * a * np.cos(lat), b * b * np.sin(lat), a * np.cos(lat), b * np.sin(lat)
    return np.sqrt((an * an + bn * bn) / (ad * ad + bd * bd))


def _np_qdrdist(latd1, lond1, latd2, lond2):
    """NumPy copy of ``bluesky/tools/geo/_geo.py:64-118`` (BlueSky is not installed here)."""
    res1 = _np_rwgs84(0.5 * (latd1 + latd2))
    a = 6378137.0
    r1, r2 = _np_rwgs84(latd1), _np_rwgs84(latd2)
    res2 = 0.5 * (abs(latd1) * (r1 + a) + abs(latd2) * (r2 + a)) / (
        np.maximum(0.000001, abs(latd1) + abs(latd2)))
    sw = (latd1 * latd2 >= 0.)
    r = sw * res1 + (1 - sw) * res2
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (latd1, lond1, latd2, lond2))
    d = r * np.arccos(np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1) + np.sin(lat1) * np.sin(lat2))
    qdr = np.degrees(np.arctan2(np.sin(lon2 - lon1) * np.cos(lat2),
                                np.cos(lat1) * np.sin(lat2)
                                - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)))
    return qdr, d / 1852.0


def test_qdrdist_against_numpy_copy(golden):
    """The points of the primitive file, in the sector (about 52 N, 4 E)."""
    d = golden("primitives.npz")
    args = [d[k] for k in ("geo_lata", "geo_lona", "geo_latb", "geo_lonb")]
    qdr, dist = geo.qdrdist(*(jnp.asarray(a) for a in args))
    want_qdr, want_dist = _np_qdrdist(*args)
    qdr, dist = np.asarray(qdr), np.asarray(dist)
    ok = np.isfinite(want_dist) & (want_dist > 1e-3)     # equal points can give NaN (arccos)
    assert ok.sum() > 100
    assert np.abs(qdr[ok] - want_qdr[ok]).max() < 1e-9
    assert np.abs(dist[ok] - want_dist[ok]).max() < 1e-9
    # the two distance functions agree to the model difference (sphere against WGS-84)
    assert np.abs(dist[ok] / d["geo_dist_nm"][ok] - 1).max() < 5e-3


def test_intruder_arrays(golden):
    d = golden("sa_seed0_random.npz")
    sc = scenario_np.to_arrays(scenario_of(d))
    n = 1 + len(d["sc_route_ids"])
    assert sc.route_lat.shape == (20, scenario_np.MAX_ROUTE_WAYPOINTS)
    assert sc.ac_mask.tolist() == [True] * n + [False] * (20 - n)
    assert sc.agent_mask.tolist() == [True] + [False] * 19
    assert sc.route_nwp.tolist() == [0] + (d["sc_route_nwp"] - 1).tolist() + [0] * (20 - n)
    # the start state of the record: position, heading and CAS of each aircraft
    for got, name in ((sc.start_lat, "lat"), (sc.start_lon, "lon"), (sc.start_hdg, "hdg"),
                      (sc.start_cas, "cas")):
        assert np.array_equal(got[:n], d[name][0]), name
    # the first active waypoint of the record (second 1)
    assert np.array_equal(sc.route_lat[1:n, 0], d["actwp_lat"][1, 1:])
    assert np.array_equal(sc.route_lon[1:n, 0], d["actwp_lon"][1, 1:])


def test_no_route_is_size_zero(golden):
    sc = scenario_np.to_arrays(scenario_of(golden("ma_n10_seed0_straight.npz")))
    assert sc.route_lat.shape == (20, 0) and sc.agent_mask.tolist() == sc.ac_mask.tolist()
    assert not sc.route_nwp.any()


def _one_intruder(waypoints, speed=150.0):
    agent = AgentSpec("KL001", (51.0, 3.0), (51.0, 6.9), 90.0, 150.0)   # goal: 1790 s away
    sector = [(50.0, 2.0), (54.0, 2.0), (54.0, 7.0), (50.0, 7.0)]
    return scenario_np.to_arrays(Scenario(center=(52.0, 4.0), sector=sector, agents=[agent],
                                          intruder_routes=[Route("AC1", waypoints, speed)]),
                                 n_aircraft=2, n_areas=1)


def _fly(sc, seconds):
    """Fly with ``jit``. Give the per-second arrays of aircraft 1 (the intruder)."""
    @jax.jit
    def run(state, sc):
        def second(s, _):
            s, _ = env.substep(s, sc)
            return s, (s.ac.lat[1], s.ac.lon[1], s.ac.hdg[1], s.lnav.on[1], s.lnav.iwp[1])
        return jax.lax.scan(second, state, None, length=seconds)
    state = env.reset(sc)
    assert bool(state.lnav.on[1]) and not bool(state.lnav.on[0])
    return [np.asarray(a) for a in run(state, sc)[1]]


def test_fly_by_turn_and_route_end():
    """A route with a 90 degree turn: north, then east."""
    turn, end = (52.3, 4.0), (52.3, 4.6)
    sc = _one_intruder([(52.0, 4.0), turn, end])
    lat, lon, hdg, on, iwp = _fly(sc, 600)
    k = int(np.argmax(iwp == 1))                       # the second of the switch
    assert 0 < k < 300 and np.all(iwp[k:] == 1)
    # the switch comes one turn distance before the waypoint (fly-by), not at the waypoint
    tas = 152.4036
    turndist = tas ** 2 / (9.80665 * np.tan(np.radians(25.0)))      # 90 degree turn: tan(45) = 1
    dist_at_switch = (turn[0] - lat[k - 1]) * 60 * 1852.0
    assert turndist - 2 * tas < dist_at_switch < turndist + 2 * tas
    assert np.abs(hdg[:k - 1]).max() < 1e-6 or np.abs(hdg[:k - 1] - 360).min() < 1e-6
    # then it flies east to the last waypoint, the route mode goes off, the track stays
    off = int(np.argmin(on))
    assert off > k and not on[off:].any()
    assert abs(lon[off] - end[1]) < 0.01 and abs(lat[off] - end[0]) < 0.01
    assert np.all(hdg[off + 30:] == hdg[-1]) and 85 < hdg[-1] < 95
    assert lon[-1] > end[1]


def test_route_of_one_waypoint():
    sc = _one_intruder([(52.0, 4.0), (52.0, 4.2)])
    lat, lon, hdg, on, iwp = _fly(sc, 200)
    off = int(np.argmin(on))
    assert on[0] and 60 < off < 120 and not on[off:].any() and not iwp.any()
    assert lon[-1] > 4.2 and 85 < hdg[-1] < 95


def test_turn_distance():
    tas = jnp.asarray(150.0)
    assert float(route.turn_distance(tas, 10.0, 10.0)) == 0.0
    assert float(route.turn_distance(tas, 350.0, 20.0)) == float(route.turn_distance(tas, 20.0, 350.0))
    radius = 150.0 ** 2 / (9.80665 * np.tan(np.radians(25.0)))
    assert abs(float(route.turn_distance(tas, 0.0, 90.0)) - radius) < 1e-9
