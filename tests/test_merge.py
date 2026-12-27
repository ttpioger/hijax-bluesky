"""Focused checks of the ``MergeEnv-v0`` port (step P4).

The golden episodes check the complete flight and the wrappers. These small
cases cover values and branches that an episode can miss: exact NM boundaries,
all 19 intruders, two resets without an update, and the two route switch rules.
"""

import random

import jax.numpy as jnp
import numpy as np
import pytest

from hijax_bluesky import aero, constants, geo, kinematics, perf, route
from hijax_bluesky.tasks import gen, merge
from hijax_bluesky.tasks.merge import MergeTask


def _empty_route_scenario(close=0, own_lat=merge.RWY_LAT, own_lon=merge.RWY_LON, own_hdg=90.0):
    """Twenty aircraft with no route; ``close`` intruders are below 4 NM."""
    lat, lon, hdg, cas = [own_lat], [own_lon], [own_hdg], [merge.AC_SPD]
    for i in range(merge.NUM_AC - 1):
        distance = 3.0 if i < close else 10.0       # NM, clearly on one side of 4
        la, lo = gen.kwikpos(own_lat, own_lon, (i * 137.508) % 360.0, distance)
        lat.append(la)
        lon.append(lo)
        hdg.append(90.0)
        cas.append(merge.AC_SPD)
    return merge.scenario_arrays(
        lat, lon, hdg, cas,
        route_lat=np.zeros((merge.NUM_AC, 0)), route_lon=np.zeros((merge.NUM_AC, 0)),
        route_nwp=np.zeros(merge.NUM_AC, dtype=np.int32),
        ac_mask=np.ones(merge.NUM_AC, dtype=bool))


def _zero_dt_task(max_steps=50):
    # No route and dt=0 keep the synthetic positions fixed while the real step,
    # observation, reward and flag code runs.
    return MergeTask(action_frequency=1, dt=0.0, max_steps=max_steps)


def _run(task, scenario):
    state, _, _ = task.reset(scenario)
    state, out = task.step(state, scenario, np.zeros((task.n_slots, 2)))
    return state, out


def test_distance_rules_at_exact_nm_boundaries():
    below10 = np.nextafter(10.0, 0.0)
    below20 = np.nextafter(20.0, 0.0)
    target = jnp.asarray([10.0, below10, 20.0, below20])
    reach = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    intruders = jnp.asarray([4.0, np.nextafter(4.0, 0.0), np.nextafter(4.0, 5.0)])
    fix, runway, count = merge.distance_rules(target, intruders, reach)
    assert fix.tolist() == [False, True, False, False]
    assert runway.tolist() == [False, False, False, True]
    assert int(count) == 1                               # exactly 4 NM is not below 4


@pytest.mark.parametrize("count", [2, 6, 19])
def test_step_counts_every_intruder_and_penalizes_each(count):
    task = _zero_dt_task()
    _, far = _run(task, _empty_route_scenario(close=0))
    _, close = _run(task, _empty_route_scenario(close=count))
    assert int(far.info["total_intrusions"][0]) == 0
    assert int(close.info["total_intrusions"][0]) == count
    assert float(far.reward[0] - close.reward[0]) == pytest.approx(count, abs=1e-12)


def test_padding_is_not_counted_as_intruders():
    task = _zero_dt_task()
    far = _empty_route_scenario(close=0)
    n_real = 3
    scenario = merge.scenario_arrays(
        far.lat[:n_real], far.lon[:n_real], far.hdg[:n_real], far.cas[:n_real],
        route_lat=np.zeros((merge.NUM_AC, 0)), route_lon=np.zeros((merge.NUM_AC, 0)),
        route_nwp=np.zeros(merge.NUM_AC, dtype=np.int32))
    # scenario_arrays repeats row 0 in the 17 padding rows and marks them false.
    assert scenario.ac_mask.tolist() == [True] * n_real + [False] * 17
    _, padded = _run(task, scenario)
    _, all_real = _run(task, far)
    assert int(padded.info["total_intrusions"][0]) == 0
    assert float(padded.reward[0]) == pytest.approx(float(all_real.reward[0]), abs=1e-12)


def test_fix_observation_is_late_and_target_switches():
    task = _zero_dt_task()
    scenario = _empty_route_scenario(own_lat=merge.FIX_LAT, own_lon=merge.FIX_LON, own_hdg=0.0)
    state, _, _ = task.reset(scenario)
    state, first = task.step(state, scenario, np.zeros((task.n_slots, 2)))
    assert float(first.obs["faf_reached"][0, 0]) == 0.0
    assert int(first.info["faf_reach"][0]) == 1
    state, second = task.step(state, scenario, np.zeros((task.n_slots, 2)))
    assert float(second.obs["faf_reached"][0, 0]) == 1.0
    assert int(second.info["faf_reach"][0]) == 1
    # The second observation uses RWY, not the FIX of the first observation.
    assert float(second.obs["waypoint_distance"][0, 0]) > 0.19


def test_runway_and_step_limit_end_together_and_final_observation_is_late():
    task = _zero_dt_task(max_steps=50)
    scenario = _empty_route_scenario()
    state, _, _ = task.reset(scenario)
    state = state._replace(
        steps=jnp.asarray(49, dtype=jnp.int32),
        wpt_reach=jnp.asarray(1, dtype=jnp.int32),
        faf_reached=jnp.asarray(1, dtype=jnp.int32))
    state, out = task.step(state, scenario, np.zeros((task.n_slots, 2)))
    assert int(state.steps) == 50
    assert bool(out.terminated[0]) and bool(out.truncated[0])
    assert float(out.obs["faf_reached"][0, 0]) == 1.0
    assert int(out.info["faf_reach"][0]) == 2
    assert np.asarray(out.obs["faf_reached"]).dtype == np.float64       # decision F


def test_two_generates_from_one_random_stream_keep_two_waypoints():
    """Decision B and C1: streams advance; no queued third route waypoint appears."""
    task = MergeTask()
    rng = random.Random(0)
    np.random.seed(123)
    first, second = task.generate(rng), task.generate(rng)
    assert not np.array_equal(first.lat, second.lat)
    for scenario in (first, second):
        assert scenario.route_nwp.tolist() == [0] + [2] * 19
        state, _, _ = task.reset(scenario)
        assert bool(np.asarray(state.lnav.on)[1:].all())
    # Each generate makes 40 Python uniform draws and 20 NumPy ADSB draws.
    expected = random.Random(0)
    for _ in range(80):
        expected.random()
    assert rng.random() == expected.random()
    expected_np = np.random.RandomState(123)
    for _ in range(40):
        expected_np.rand(1)
    assert np.random.rand() == expected_np.rand()


def test_merge_seed_rule_decision_b():
    task = MergeTask()
    integer = task.generate(3)
    np.random.seed(3)
    python = task.generate(random.Random(3))
    assert all(np.array_equal(a, b) for a, b in zip(integer, python))

    expected_seed = int(np.random.default_rng(3).integers(0, 2**32, dtype=np.uint64))
    from_generator = task.generate(np.random.default_rng(3))
    from_integer = task.generate(expected_seed)
    assert all(np.array_equal(a, b) for a, b in zip(from_generator, from_integer))
    with pytest.raises(TypeError):
        task.generate(np.random.RandomState(3))
    with pytest.raises(TypeError):
        task.generate(True)


def test_raw_agent_waypoints_and_wrapped_route_waypoints():
    scenario = MergeTask().generate(0)
    assert scenario.wpt_lat[0] == merge.FIX_LAT and scenario.wpt_lon[0] == merge.FIX_LON
    assert scenario.rwy_lat[0] == merge.RWY_LAT and scenario.rwy_lon[0] == merge.RWY_LON
    assert scenario.route_lat[1, 0] == merge._wrap_lat(merge.FIX_LAT)
    assert scenario.route_lon[1, 0] == merge._wrap_lon(merge.FIX_LON)
    assert scenario.route_lat[1, 1] == merge._wrap_lat(merge.RWY_LAT)
    assert scenario.route_lon[1, 1] == merge._wrap_lon(merge.RWY_LON)
    assert scenario.route_lat[1, 0] != merge.FIX_LAT
    assert scenario.route_lon[1, 0] != merge.FIX_LON


def _route_scenario(one_waypoint=False, turndist=0.0):
    """One intruder 100 m from its first waypoint, flying away from it."""
    lat0, lon0 = 52.0, 4.0
    wp_lat = lat0 + 100.0 / 111000.0
    wp_lon = lon0
    next_lat, next_lon = wp_lat + 0.01, wp_lon + 0.01
    route_lat = np.array([[0.0, 0.0], [wp_lat, next_lat if not one_waypoint else wp_lat]])
    route_lon = np.array([[0.0, 0.0], [wp_lon, next_lon if not one_waypoint else wp_lon]])
    if one_waypoint:
        route_lat, route_lon = route_lat[:, :1], route_lon[:, :1]
    scenario = merge.scenario_arrays(
        [lat0, lat0], [lon0, lon0], [0.0, 180.0], [100.0, 100.0],
        route_lat=route_lat, route_lon=route_lon,
        route_nwp=np.array([0, 1 if one_waypoint else 2], dtype=np.int32), n_slots=2)
    ac = kinematics.create(jnp.asarray(scenario.lat), jnp.asarray(scenario.lon),
                           jnp.asarray(scenario.hdg), jnp.asarray(scenario.cas), merge.ALTITUDE)
    ac = ac._replace(tas=jnp.asarray([100.0, 100.0]))
    qdr, _ = geo.qdrdist(ac.lat[1], ac.lon[1], jnp.asarray(wp_lat), jnp.asarray(wp_lon))
    ac = ac._replace(hdg=ac.hdg.at[1].set(qdr + 180.0), ap_trk=ac.ap_trk.at[1].set(qdr + 180.0))
    lnav = route.Lnav(
        on=jnp.asarray([False, True]), iwp=jnp.zeros(2, dtype=jnp.int32),
        wp_lat=jnp.asarray([0.0, wp_lat]), wp_lon=jnp.asarray([0.0, wp_lon]),
        legdir=jnp.asarray([-999.0, qdr]), turndist=jnp.asarray([1.0, turndist]),
        last=jnp.zeros(2, dtype=bool))
    return scenario, ac, lnav, (wp_lat, wp_lon, next_lat, next_lon, qdr)


def test_route_too_close_rule_switches_even_with_zero_turn_distance():
    scenario, ac, lnav, (wp_lat, wp_lon, next_lat, next_lon, _) = _route_scenario()
    new, _ = route.update(lnav, ac, scenario)
    assert int(new.iwp[1]) == 1
    assert bool(new.last[1]) and bool(new.on[1])
    assert float(new.wp_lat[1]) == next_lat and float(new.wp_lon[1]) == next_lon


def test_route_last_waypoint_flag_ends_route():
    scenario, ac, lnav, _ = _route_scenario(one_waypoint=True, turndist=1000.0)
    # Fly towards the only waypoint: the ordinary turn-distance rule reaches it.
    ac = ac._replace(hdg=ac.hdg.at[1].set(lnav.legdir[1]), ap_trk=ac.ap_trk.at[1].set(lnav.legdir[1]))
    new, _ = route.update(lnav, ac, scenario)
    assert not bool(new.on[1])
    assert bool(new.last[1])                 # the flight alone cannot show this flag


def test_merge_turn_distance_and_turn_rate_use_25_degree_bank():
    tas = jnp.asarray(150.0)
    expected = 150.0**2 / (constants.G0 * np.tan(np.radians(25.0)))
    assert float(route.turn_distance(tas, 0.0, 90.0)) == pytest.approx(expected, rel=1e-14)
    ac = kinematics.create(jnp.asarray([52.0]), jnp.asarray([4.0]), jnp.asarray([0.0]),
                           jnp.asarray([100.0]), merge.ALTITUDE)
    ac = ac._replace(tas=jnp.asarray([150.0]), ap_trk=jnp.asarray([90.0]),
                     selspd=aero.vtas2cas(jnp.asarray(150.0), merge.ALTITUDE))
    new, _ = kinematics.substep(ac, 5.0, merge.ALTITUDE, phase=perf.CR)
    # substep uses the TAS after its speed update for the turn rate.
    rate = np.degrees(constants.G0 * np.tan(np.radians(25.0)) / float(new.tas[0]))
    assert float(new.hdg[0]) == pytest.approx(5.0 * rate, rel=1e-14)


def test_merge_speed_limits_and_axmax_clamp():
    h = merge.ALTITUDE
    assert perf.cas_limits() == (perf.A320.vmin_cas, perf.A320.vmax_cas)
    assert perf.A320.vmin_cas == 67.0 and perf.A320.vmax_cas == 163.0
    assert perf.A320.mmo == 0.8
    mach_tas = aero.vmach2tas(perf.A320.mmo, h)
    assert float(perf.limit_tas(2.0 * mach_tas, h)) == pytest.approx(float(mach_tas), rel=1e-14)
    low_tas = aero.vcas2tas(10.0, h)
    assert float(aero.vtas2cas(perf.limit_tas(low_tas, h), h)) == pytest.approx(67.0, rel=1e-14)
    pf = perf.update(jnp.asarray([100.0]), jnp.asarray([0.0]), h, phase=perf.CR)
    assert float((pf.max_thrust - pf.drag)[0] / perf.A320.mass) < 0.5
    assert float(pf.axmax[0]) == 0.5


def test_route_weighted_check_masks_only_undefined_weights():
    import gym_replay
    measure = gym_replay.MergeRouteChecks._weighted
    assert measure(np.array([np.nan, 1.0]), np.array([0.0, 2.0])) == 2.0
    assert measure(np.array([np.nan, 1.0]), np.array([1.0, 2.0])) == float("inf")


# --------------------------------------------------------------------------
# The helper of the replay (``gym_replay.MergeRouteChecks``) with known errors
# --------------------------------------------------------------------------
EARTH = 6371000.0             # m, written here again: the test does not take it from the helper
ROUTE_END = 4                 # first update with LNAV off


def _route_record():
    """Two aircraft, 8 updates at 60 deg N. The intruder flies 1000 m per update to the east.

    Its waypoint is 370 km ahead at row 0. The distance of update u is that from row u - 1. The
    route ends at update 4, so the frozen distance is that of update 3 (from row 2): 368 km.
    """
    rows = 8
    metres_east = np.array([1000.0 * u for u in range(rows)])
    degrees = np.degrees(metres_east / (EARTH * np.cos(np.radians(60.0))))
    d = {"lat": np.full((rows, 2), 60.0), "lon": np.stack([degrees, degrees], axis=1),
         "hdg": np.full((rows, 2), 90.0), "actwp_lat": np.full((rows, 2), 60.0),
         "distflown": np.stack([metres_east, metres_east], axis=1),
         "swlnav": np.ones((rows, 2))}
    d["actwp_lon"] = np.full((rows, 2), np.degrees(370e3 / (EARTH * np.cos(np.radians(60.0)))))
    d["swlnav"][ROUTE_END:, 1] = 0.0
    d["swlnav"][:, 0] = 0.0                                  # the ownship has no route
    return d


def _route_checks(north=None, east=None, hdg=None, aircraft=1):
    """Give the two checks for known errors per update: north, east [m] and heading [deg]."""
    import types

    import gym_replay
    d = _route_record()
    lat, lon, heading = d["lat"].copy(), d["lon"].copy(), d["hdg"].copy()
    if north is not None:
        lat[:, aircraft] += np.degrees(np.asarray(north) / EARTH)
    if east is not None:
        lon[:, aircraft] += np.degrees(np.asarray(east) / (EARTH * np.cos(np.radians(60.0))))
    if hdg is not None:
        heading[:, aircraft] += hdg
    ac = lambda u: types.SimpleNamespace(lat=lat[u], lon=lon[u], hdg=heading[u])
    checks, out = gym_replay.MergeRouteChecks(d, 2), {}
    checks.capture(0, ac(0))
    for u in range(1, len(lat)):
        checks.update(out, u, ac(u))
    return out["intruder_heading_times_distance"], out["intruder_position_after_route_end"]


def _at(update, value, rows=8):
    return np.where(np.arange(rows) == update, value, 0.0)


def test_route_checks_give_zero_without_an_error():
    assert _route_checks() == (0.0, 0.0)


@pytest.mark.parametrize("update, distance", [(1, 370e3), (3, 368e3), (4, 368e3), (7, 368e3)])
def test_route_heading_check_is_the_error_times_the_frozen_distance(update, distance):
    """1e-6 deg at 370 km is 6.46e-3 m. After the route end the distance of the last LNAV-on update stays."""
    heading, position = _route_checks(hdg=_at(update, 1e-6))
    assert heading == pytest.approx(np.radians(1e-6) * distance, rel=1e-6)
    assert position == 0.0


def test_route_heading_check_takes_the_short_way_round():
    heading, _ = _route_checks(hdg=_at(2, 360.0 - 1e-6))
    assert heading == pytest.approx(np.radians(1e-6) * 369e3, rel=1e-6)


@pytest.mark.parametrize("axis", ["north", "east"])
def test_route_position_check_gives_the_heading_error_at_the_route_end(axis):
    """An error of angle * distance flown since the route end gives angle * frozen distance.

    A larger constant error starts before the route end. The check must remove it: it comes from
    the flight with LNAV on, which the ordinary limits cover.
    """
    angle, since = 1e-6, np.maximum(1000.0 * (np.arange(8) - (ROUTE_END - 1)), 0.0)
    heading, position = _route_checks(**{axis: 5.0 + angle * since})
    assert position == pytest.approx(angle * 368e3, rel=1e-6)
    assert heading == 0.0


def test_route_position_check_removes_the_error_of_the_last_lnav_update():
    """The error of update 3 (last with LNAV on) is the base, not that of update 2 or 4."""
    error = np.array([0.0, 0.0, 0.0, 2.0, 2.5, 2.5, 2.5, 2.5])
    _, position = _route_checks(north=error)
    assert position == pytest.approx(0.5 * 368e3 / 1000.0, rel=1e-6)     # largest at 1000 m
    assert _route_checks(north=np.full(8, 5.0))[1] == pytest.approx(0.0, abs=1e-6)


def test_route_checks_do_not_use_the_ownship():
    assert _route_checks(north=np.arange(8.0), hdg=_at(5, 1.0), aircraft=0) == (0.0, 0.0)


def test_replay_sees_a_wrong_value_of_each_route_field():
    """A record with one changed value per route field gives that difference for each field."""
    import gym_cases
    fields = ("swlnav", "actwp_lat", "actwp_lon", "swlastwp", "swvnav", "turndist", "curlegdir")
    c = gym_cases.Case("merge_seed0_runway")
    good = c.flight(True, 1)
    c.d = dict(c.d, **{field: c.d[field].astype(float) for field in fields})
    for field in fields:
        c.d[field][3, 2] += 0.5                              # update 3, intruder 2
    bad = c.flight(True, 1)
    for field in fields:
        assert good[field] < 1e-9 and bad[field] == pytest.approx(0.5, abs=1e-9), field


def test_merge_drift_weight_is_in_metres():
    """The weight of the drift checks is the distance to the target of the ownship, in m."""
    import gym_cases
    import gym_replay
    c = gym_cases.Case("merge_seed0_runway")
    d = c.d
    rows = np.r_[0, np.asarray(d["decision_end_update"], dtype=int)]
    before = np.flatnonzero(d["info_faf_reach"] == 0)        # the target is the fix
    want = gym_replay.distance_m(d["lat"][rows[before], 0], d["lon"][rows[before], 0],
                                 d["env_wpt_lat"], d["env_wpt_lon"])
    got = np.asarray(c.drift().distance)[before].reshape(-1)
    assert len(before) > 5 and want.max() > 5e4              # more than 50 km: not a value in km
    assert np.allclose(got, want.reshape(-1), rtol=5e-3, atol=0)


def test_merge_records_have_vnav_off_and_reference_faf_dtype():
    import gym_cases
    import gym_replay
    for name in gym_cases.MERGE_FILES:
        d, _ = gym_replay.load(name)
        assert np.all(d["swvnav"] == 0.0), name
        assert np.all(d["ap_alt"] == merge.ALTITUDE) and np.all(d["tgt_alt"] == merge.ALTITUDE)
        assert all(np.dtype(str(x)) == np.dtype(np.int64)
                   for x in d["obs_dtype_faf_reached"]), name


def test_merge_static_phase_rejects_other_phases_and_bad_altitudes():
    with pytest.raises(ValueError):
        perf.check_phase(perf.CR, 10000.0 * constants.FT)
    with pytest.raises(ValueError):
        perf.check_phase(perf.CR, 35001.0 * constants.FT)
    with pytest.raises(ValueError):
        MergeTask(phase=3)
    with pytest.raises(ValueError, match="scalar"):
        perf.check_phase(perf.CR, jnp.asarray([100.0]))
    with pytest.raises(ValueError, match="scalar"):
        perf.update(jnp.asarray([100.0]), jnp.asarray([0.0]),
                    jnp.asarray([merge.ALTITUDE]), phase=perf.CR)
    # Both ends of the accepted interval are intentional: the lower end is
    # exclusive and the upper end is inclusive, as in the BlueSky segment.
    perf.check_phase(perf.CR, 10000.0 * constants.FT + 1.0)
    perf.check_phase(perf.CR, 35000.0 * constants.FT)
