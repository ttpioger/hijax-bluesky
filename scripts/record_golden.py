"""Record golden data from BlueSky for the fidelity tests.

Run this script with the Python of the reference repo (it has BlueSky):

    cd ~/PycharmProjects/hijax-bluesky
    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_golden.py

The script does not import JAX or this package. It writes ``.npz`` files:

- ``primitives.npz``: inputs and BlueSky outputs of the pure functions (test 1).
- ``onestep.npz``: aircraft with commands, one state per second (test 2).
- ``ma_*.npz`` / ``sa_*.npz``: full episodes of the competition environments,
  one state per second (tests 3 and 4).
- ``obs_ma_*.npz`` (only with ``--kinds ma_obs``): the observations that the MA
  environment returns, for the same episodes as ``ma_*.npz`` (test 6):

      ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_golden.py --kinds ma_obs

  This run writes only the ``obs_ma_*.npz`` files and ``manifest_obs.json``.
- ``obs_sa_*.npz`` (only with ``--kinds sa_obs``): the same for the SA
  environment and the episodes of ``sa_*.npz``. This run writes only these
  files and ``manifest_obs_sa.json``.

All arrays are float64 unless the name says otherwise. NaN marks "no value"
(padding, or an aircraft that does not exist at that second).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_REF = Path.home() / "PycharmProjects" / "bluesky-gym"

ALTITUDE = 350.0  # m, the constant altitude of the competition environments
MPS2KT = 1.94384  # the factor of core/actions.py

METRIC_KEYS = (
    "total_reward", "flight_time", "waypoint_reached",
    "intrusion_events", "intrusion_time",
    "sector_exit_events", "time_outside_sector",
    "restricted_area_events", "time_in_restricted_area",
)

# name -> function that gives the full BlueSky array (one value per aircraft)
STATE_FIELDS = {
    "lat": lambda bs: bs.traf.lat,
    "lon": lambda bs: bs.traf.lon,
    "alt": lambda bs: bs.traf.alt,
    "hdg": lambda bs: bs.traf.hdg,
    "trk": lambda bs: bs.traf.trk,
    "tas": lambda bs: bs.traf.tas,
    "cas": lambda bs: bs.traf.cas,
    "gs": lambda bs: bs.traf.gs,
    "ax": lambda bs: bs.traf.ax,
    "selspd": lambda bs: bs.traf.selspd,          # selected speed (CAS, m/s)
    "ap_trk": lambda bs: bs.traf.ap.trk,          # autopilot target track
    "ap_tas": lambda bs: bs.traf.ap.tas,          # autopilot target TAS
    "tgt_hdg": lambda bs: bs.traf.aporasas.hdg,   # target heading of the last update
    "tgt_tas": lambda bs: bs.traf.aporasas.tas,   # target TAS after the limits
    "fuelflow": lambda bs: bs.traf.perf.fuelflow,  # kg/s
    "distflown": lambda bs: bs.traf.distflown,     # m, since the creation
    "axmax": lambda bs: bs.traf.perf.axmax,
    "vmin": lambda bs: bs.traf.perf.vmin,
    "vmax": lambda bs: bs.traf.perf.vmax,
    "phase": lambda bs: bs.traf.perf.phase,
    "swlnav": lambda bs: bs.traf.swlnav,
    "actwp_lat": lambda bs: bs.traf.actwp.lat,
    "actwp_lon": lambda bs: bs.traf.actwp.lon,
}
# more fields for onestep.npz only (inputs of the axmax formula)
PERF_FIELDS = {
    "drag": lambda bs: bs.traf.perf.drag,
    "max_thrust": lambda bs: bs.traf.perf.max_thrust,
    "thrust": lambda bs: bs.traf.perf.thrust,
    "bankdef": lambda bs: bs.traf.ap.bankdef,
    "turnphi": lambda bs: bs.traf.ap.turnphi,
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def snapshot(bs, ids, fields):
    """Give {name: array[len(ids)]} of the present BlueSky state. NaN = no aircraft."""
    idx = np.array(bs.traf.id2idx(list(ids)), dtype=int)
    alive = idx >= 0
    out = {"alive": alive.copy()}
    for name, get in fields.items():
        full = np.asarray(get(bs), dtype=float)
        row = np.full(len(ids), np.nan)
        row[alive] = full[idx[alive]]
        out[name] = row
    return out


def stack_snapshots(snaps):
    return {k: np.stack([s[k] for s in snaps]) for k in snaps[0]}


def versions(ref):
    import importlib.metadata as md
    out = {}
    for pkg in ("bluesky-simulator", "openap", "numpy", "matplotlib", "shapely",
                "gymnasium", "pettingzoo"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not installed"
    try:
        out["reference_commit"] = subprocess.check_output(
            ["git", "-C", str(ref), "rev-parse", "HEAD"], text=True).strip()
        out["reference_branch"] = subprocess.check_output(
            ["git", "-C", str(ref), "branch", "--show-current"], text=True).strip()
    except Exception as exc:  # the record is still valid without the commit
        out["reference_commit"] = f"unknown ({exc})"
    out["python"] = sys.version.split()[0]
    return out


def scenario_arrays(scenario):
    """Give the scenario as padded arrays (prefix ``sc_``)."""
    obst = [np.asarray(o.vertices, dtype=float) for o in scenario.obstacles]
    vmax = max([len(o) for o in obst], default=0)
    obst_pad = np.full((len(obst), vmax, 2), np.nan)
    for i, o in enumerate(obst):
        obst_pad[i, :len(o)] = o
    routes = [np.asarray(r.waypoints, dtype=float) for r in scenario.intruder_routes]
    wmax = max([len(r) for r in routes], default=0)
    route_pad = np.full((len(routes), wmax, 2), np.nan)
    for i, r in enumerate(routes):
        route_pad[i, :len(r)] = r
    return {
        "sc_center": np.asarray(scenario.center, dtype=float),
        "sc_sector": np.asarray(scenario.sector, dtype=float),
        "sc_obstacles": obst_pad,
        "sc_obstacle_nvert": np.array([len(o) for o in obst], dtype=int),
        "sc_agent_ids": np.array([a.ac_id for a in scenario.agents]),
        "sc_agent_start": np.array([a.start for a in scenario.agents], dtype=float),
        "sc_agent_goal": np.array([a.goal for a in scenario.agents], dtype=float),
        "sc_agent_heading": np.array([a.heading for a in scenario.agents], dtype=float),
        "sc_agent_speed": np.array([a.speed for a in scenario.agents], dtype=float),
        "sc_route_ids": np.array([r.ac_id for r in scenario.intruder_routes]),
        "sc_route_waypoints": route_pad,
        "sc_route_nwp": np.array([len(r) for r in routes], dtype=int),
        "sc_route_speed": np.array([r.speed for r in scenario.intruder_routes], dtype=float),
    }


def env_params(env):
    keys = ("d_heading", "d_speed", "action_frequency", "reach_reward", "drift_penalty",
            "intrusion_penalty", "restricted_area_penalty", "sector_exit_penalty",
            "episode_time_limit", "intrusion_distance", "distance_margin", "ac_spd",
            "altitude")
    return {k: float(getattr(env, k)) for k in keys}


class SecondRecorder:
    """Records one state per simulated second through a patch of ``bs.sim.step``."""

    def __init__(self, bs):
        self.bs = bs
        self.active = False
        self._orig_step = bs.sim.step
        bs.sim.step = self._step

    def begin(self, ids, metric_ids, get_metrics):
        self.ids = list(ids)
        self.metric_ids = list(metric_ids)
        self.get_metrics = get_metrics
        self.snaps = [snapshot(self.bs, self.ids, STATE_FIELDS)]
        self.metrics = {}
        self.store_metrics()
        self.active = True

    @property
    def second(self):
        return len(self.snaps) - 1

    def store_metrics(self):
        m = self.get_metrics()
        self.metrics[self.second] = np.array(
            [[float(m[a][k]) for k in METRIC_KEYS] for a in self.metric_ids])

    def _step(self, *args, **kwargs):
        if self.active:
            self.store_metrics()          # metrics after the previous second
        out = self._orig_step(*args, **kwargs)
        if self.active:
            self.snaps.append(snapshot(self.bs, self.ids, STATE_FIELDS))
        return out

    def end(self):
        self.store_metrics()
        self.active = False
        n = len(self.snaps)
        assert sorted(self.metrics) == list(range(n)), "a second has no metric record"
        out = stack_snapshots(self.snaps)
        out["metrics"] = np.stack([self.metrics[i] for i in range(n)])
        return out


def make_policy(name, rng, d_heading):
    """Give f(hdg, qdr_goal) -> action[2] in [-1, 1]."""
    def straight(hdg, qdr):
        return np.zeros(2)

    def random(hdg, qdr):
        return rng.uniform(-1.0, 1.0, 2)

    def noisy_goal(hdg, qdr):
        err = (qdr - hdg + 180.0) % 360.0 - 180.0
        a_h = np.clip(err / d_heading + 0.3 * rng.standard_normal(), -1.0, 1.0)
        return np.array([a_h, rng.uniform(-1.0, 1.0)])

    return {"straight": straight, "random": random, "noisy_goal": noisy_goal}[name]


def save(path, meta, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
    return path.stat().st_size / 1e6


# --------------------------------------------------------------------------
# episodes
# --------------------------------------------------------------------------
def pack_observations(agents, records):
    """Give ``obs_<key>[record, agent, slot]`` (NaN = agent absent) from a list of obs dicts."""
    first = next(iter(records[0].values()))
    out = {}
    for key, value in first.items():
        arr = np.full((len(records), len(agents), len(value)), np.nan)
        for r, obs in enumerate(records):
            for a, o in obs.items():
                arr[r, agents.index(a)] = o[key]
        out[f"obs_{key}"] = arr
    out["obs_keys"] = np.array(list(first))
    return out


def record_ma(bs, rec, env, seed, policy_name, max_decisions, obs_every=0):
    """Record one MA episode. With ``obs_every`` > 0, also keep the observations
    of the reset, of each ``obs_every``-th decision and of each decision in
    which an agent ends (``obs_decision`` = decision index, -1 = reset)."""
    from core.tools import kwikqdrdist
    obs, _ = env.reset(seed=seed)
    obs_records, obs_decision = [obs], [-1]
    agents = list(env.possible_agents)
    rec.begin(agents, agents, lambda: env.metrics)
    rng = np.random.default_rng(10_000 + seed)
    policy = make_policy(policy_name, rng, env.d_heading)
    n = len(agents)
    actions, rewards, term, trunc, start_sec, end_sec = [], [], [], [], [], []
    while env.agents and len(actions) < max_decisions:
        act = np.full((n, 2), np.nan)
        act_dict = {}
        for a in env.agents:
            i = bs.traf.id2idx(a)
            qdr, _ = kwikqdrdist(bs.traf.lat[i], bs.traf.lon[i], *env._goal[a])
            act[agents.index(a)] = policy(bs.traf.hdg[i], qdr)
            act_dict[a] = act[agents.index(a)].copy()
        start_sec.append(rec.second)
        obs, rew, ter, tru, _ = env.step(act_dict)
        end_sec.append(rec.second)
        if obs_every and (len(actions) % obs_every == 0 or any(ter.values()) or any(tru.values())):
            obs_records.append(obs)
            obs_decision.append(len(actions))
        actions.append(act)
        rewards.append([rew.get(a, np.nan) for a in agents])
        term.append([int(ter[a]) if a in ter else -1 for a in agents])
        trunc.append([int(tru[a]) if a in tru else -1 for a in agents])
    arrays = rec.end()
    arrays.update(scenario_arrays(env.scenario))
    arrays.update(
        ids=np.array(agents), actions=np.array(actions), rewards=np.array(rewards, dtype=float),
        terminated=np.array(term, dtype=np.int8), truncated=np.array(trunc, dtype=np.int8),
        decision_start_second=np.array(start_sec), decision_end_second=np.array(end_sec),
        metric_keys=np.array(METRIC_KEYS))
    if obs_every:
        arrays.update(pack_observations(agents, obs_records))
        arrays["obs_decision"] = np.array(obs_decision)
    return arrays


def record_sa(bs, rec, env, seed, policy_name, max_decisions, obs_every=0):
    """Record one SA episode. ``obs_every``: as ``record_ma``."""
    from core.tools import kwikqdrdist
    obs, _ = env.reset(seed=seed)
    obs_records, obs_decision = [{env.agent: obs}], [-1]
    ids = [env.agent] + list(env.intruder_ids)
    rec.begin(ids, [env.agent], lambda: env.metrics)
    rng = np.random.default_rng(20_000 + seed)
    policy = make_policy(policy_name, rng, env.d_heading)
    actions, rewards, term, trunc, start_sec, end_sec = [], [], [], [], [], []
    done = False
    while not done and len(actions) < max_decisions:
        i = bs.traf.id2idx(env.agent)
        qdr, _ = kwikqdrdist(bs.traf.lat[i], bs.traf.lon[i], env.goal_lat, env.goal_lon)
        act = policy(bs.traf.hdg[i], qdr)
        start_sec.append(rec.second)
        obs, rew, ter, tru, _ = env.step(act.copy())
        end_sec.append(rec.second)
        if obs_every and (len(actions) % obs_every == 0 or ter or tru):
            obs_records.append({env.agent: obs})
            obs_decision.append(len(actions))
        actions.append(act)
        rewards.append(rew)
        term.append(int(ter))
        trunc.append(int(tru))
        done = ter or tru
    arrays = rec.end()
    arrays.update(scenario_arrays(env.scenario))
    arrays.update(
        ids=np.array(ids), actions=np.array(actions), rewards=np.array(rewards, dtype=float),
        terminated=np.array(term, dtype=np.int8), truncated=np.array(trunc, dtype=np.int8),
        decision_start_second=np.array(start_sec), decision_end_second=np.array(end_sec),
        metric_keys=np.array(METRIC_KEYS))
    if obs_every:
        arrays.update(pack_observations([env.agent], obs_records))
        arrays["obs_decision"] = np.array(obs_decision)
    return arrays


def delete_areas(bs, env):
    for name in getattr(env, "_area_names", []):
        bs.tools.areafilter.deleteArea(name)
    env._area_names = []


# --------------------------------------------------------------------------
# one-step data
# --------------------------------------------------------------------------
def record_onestep(bs, seconds, n_random):
    """Aircraft with heading and speed commands. One state per second."""
    rng = np.random.default_rng(1)
    bs.traf.reset()
    # (heading, CAS, heading command or None, speed command in m/s CAS or None)
    crafted = [
        (90.0, 150.0, None, None),      # no command
        (90.0, 150.0, 120.0, None),     # right turn
        (90.0, 150.0, 60.0, None),      # left turn
        (350.0, 150.0, 20.0, None),     # right turn across 0 / 360
        (10.0, 150.0, -20.0, None),     # left turn across 0 / 360
        (45.0, 150.0, -135.0, None),    # 180 degree turn
        (90.0, 150.0, 90.5, None),      # turn smaller than one second of turn rate
        (90.0, 130.0, None, 150.0),     # speed up
        (90.0, 150.0, None, 130.0),     # slow down
        (90.0, 150.0, None, 150.2),     # speed change smaller than one second
        (90.0, 150.0, None, 200.0),     # speed command above the limit
        (90.0, 100.0, None, 40.0),      # speed command below the limit
        (200.0, 140.0, 100.0, 160.0),   # turn and speed up together
    ]
    n = len(crafted) + n_random
    ids = [f"T{i:03d}" for i in range(n)]
    lat0 = 52.0 + rng.uniform(-1.5, 1.5, n)
    lon0 = 4.0 + rng.uniform(-2.5, 2.5, n)
    hdg0 = np.array([c[0] for c in crafted] + list(rng.uniform(0.0, 360.0, n_random)))
    cas0 = np.array([c[1] for c in crafted] + list(rng.uniform(70.0, 160.0, n_random)))
    for i in range(n):
        bs.traf.cre(ids[i], actype="A320", aclat=float(lat0[i]), aclon=float(lon0[i]),
                    achdg=float(hdg0[i]), acspd=float(cas0[i]), acalt=ALTITUDE)
    bs.stack.stack("RESO OFF")

    fields = {**STATE_FIELDS, **PERF_FIELDS}
    snaps = [snapshot(bs, ids, fields)]
    cmd_hdg = np.full((seconds, n), np.nan)      # value in the HDG command text (deg)
    cmd_spd = np.full((seconds, n), np.nan)      # value in the SPD command text (kts)
    for k in range(seconds):
        for i in range(n):
            j = bs.traf.id2idx(ids[i])
            h = s = None
            if i < len(crafted):
                if k == 0:
                    h = crafted[i][2]
                    s = None if crafted[i][3] is None else crafted[i][3] * MPS2KT
            else:
                # the same formulas as core/actions.py, d_heading 45, d_speed 20 / 3
                if rng.random() < 0.1:
                    a = rng.uniform(-1.0, 1.0)
                    h = float(((bs.traf.hdg[j] + a * 45.0 + 180) % 360) - 180)
                if rng.random() < 0.1:
                    a = rng.uniform(-1.0, 1.0)
                    s = float((bs.traf.cas[j] + a * (20 / 3) / MPS2KT) * MPS2KT)
            if h is not None:
                bs.stack.stack(f"HDG {ids[i]} {h}")
                cmd_hdg[k, i] = h
            if s is not None:
                bs.stack.stack(f"SPD {ids[i]} {s}")
                cmd_spd[k, i] = s
        bs.sim.step()
        snaps.append(snapshot(bs, ids, fields))

    arrays = stack_snapshots(snaps)
    arrays.update(ids=np.array(ids), cmd_hdg=cmd_hdg, cmd_spd_kts=cmd_spd,
                  n_crafted=np.array(len(crafted)), simdt=np.array(float(bs.sim.simdt)))
    perf = bs.traf.perf
    for name in ("mass", "Sref", "engnum", "engthrmax", "engbpr", "cd0_clean", "k_clean",
                 "vminer", "vmaxer", "mmo", "hmax", "cd0", "k",
                 "ff_coeff_a", "ff_coeff_b", "ff_coeff_c"):
        arrays[f"perf_{name}"] = np.asarray(getattr(perf, name), dtype=float)
    bs.traf.reset()
    return arrays


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------
def record_primitives(bs, n_scenarios):
    from bluesky.tools import aero, areafilter
    from core.scenario import ScenarioGenerator
    from core.tools import kwikqdrdist

    rng = np.random.default_rng(2)
    out = {}

    # distance and bearing
    n = 2000
    lata = 52.0 + rng.uniform(-3, 3, n)
    lona = 4.0 + rng.uniform(-5, 5, n)
    latb = lata + rng.uniform(-3, 3, n) * rng.choice([1.0, 1e-3, 1e-6], n)
    lonb = lona + rng.uniform(-5, 5, n) * rng.choice([1.0, 1e-3, 1e-6], n)
    lata[:5], lona[:5], latb[:5], lonb[:5] = 52.0, 179.9, 52.1, -179.9   # wrap at 180
    latb[5:10], lonb[5:10] = lata[5:10], lona[5:10]                        # zero distance
    qdr, dist = kwikqdrdist(lata, lona, latb, lonb)
    out.update(geo_lata=lata, geo_lona=lona, geo_latb=latb, geo_lonb=lonb,
               geo_qdr=qdr, geo_dist_nm=dist)

    # speed conversions at the constant altitude
    spd = np.concatenate([rng.uniform(0.0, 340.0, 2000), [0.0, 0.05, 0.1, 1.0, 1.999, 2.0, 2.001]])
    h = np.full(spd.shape, ALTITUDE)
    p, rho, temp = aero.vatmos(np.array([ALTITUDE]))
    out.update(
        aero_h=np.array(ALTITUDE), aero_p=p, aero_rho=rho, aero_temp=temp, aero_spd=spd,
        aero_vtas2cas=aero.vtas2cas(spd, h), aero_vcas2tas=aero.vcas2tas(spd, h),
        aero_vtas2mach=aero.vtas2mach(spd, h),
        aero_vmach2tas=aero.vmach2tas(spd / 340.0, h), aero_mach_in=spd / 340.0,
        aero_vcasormach2tas=aero.vcasormach2tas(spd, h),
        aero_casmach_thr=np.array(float(aero.casmach_thr)))

    # speed limits of the A320 at the constant altitude
    bs.traf.reset()
    intent = np.concatenate([np.linspace(0.0, 340.0, 681), rng.uniform(0.0, 340.0, 300)])
    for i in range(len(intent)):
        bs.traf.cre(f"L{i:04d}", actype="A320", aclat=52.0, aclon=4.0,
                    achdg=0.0, acspd=150.0, acalt=ALTITUDE)
    zeros = np.zeros(len(intent))
    perf = bs.traf.perf
    allow_tas, _, allow_h = perf.limits(intent.copy(), zeros.copy(),
                                        np.full(len(intent), ALTITUDE), zeros.copy())
    out.update(lim_intent_tas=intent, lim_allow_tas=np.asarray(allow_tas, dtype=float),
               lim_allow_h=np.asarray(allow_h, dtype=float),
               lim_vmin=np.asarray(perf.vmin, dtype=float),
               lim_vmax=np.asarray(perf.vmax, dtype=float),
               lim_mmo=np.asarray(perf.mmo, dtype=float),
               lim_hmax=np.asarray(perf.hmax, dtype=float),
               lim_phase=np.asarray(perf.phase, dtype=float))
    bs.traf.reset()

    # point in polygon: the polygons of generated scenarios
    polys = []
    for seed in range(n_scenarios):
        gen = ScenarioGenerator(n_obstacles=5, n_intruders=0, n_agents=2)
        sc = gen.generate(np.random.default_rng(seed))
        polys.append(np.asarray(sc.sector, dtype=float))
        polys.extend(np.asarray(o.vertices, dtype=float) for o in sc.obstacles)
    vmax = max(len(p_) for p_ in polys)
    n_pts = 2000
    poly_pad = np.full((len(polys), vmax, 2), np.nan)
    pts_all = np.zeros((len(polys), n_pts, 2))
    inside_all = np.zeros((len(polys), n_pts), dtype=bool)
    kind_all = np.zeros((len(polys), n_pts), dtype=np.int8)   # 0 random, 1 near edge, 2 on vertex, 3 on edge
    for i, poly in enumerate(polys):
        poly_pad[i, :len(poly)] = poly
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        span = hi - lo
        pts = rng.uniform(lo - 0.2 * span, hi + 0.2 * span, (n_pts, 2))
        nxt = np.roll(poly, -1, axis=0)
        # points near the edges (both sides)
        m = 600
        e = rng.integers(0, len(poly), m)
        t = rng.uniform(0.0, 1.0, m)[:, None]
        on_edge = poly[e] + t * (nxt[e] - poly[e])
        normal = np.stack([-(nxt[e] - poly[e])[:, 1], (nxt[e] - poly[e])[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        offs = rng.choice([1e-3, 1e-6, 1e-9, 1e-12], m) * rng.choice([-1.0, 1.0], m)
        pts[:m] = on_edge + offs[:, None] * normal
        kind_all[i, :m] = 1
        # points on the vertices and on the edge midpoints (boundary rule)
        nv = len(poly)
        pts[m:m + nv] = poly
        kind_all[i, m:m + nv] = 2
        pts[m + nv:m + 2 * nv] = 0.5 * (poly + nxt)
        kind_all[i, m + nv:m + 2 * nv] = 3
        name = f"golden_poly_{i}"
        areafilter.defineArea(name, "POLY", [c for v in poly for c in v])
        inside_all[i] = areafilter.checkInside(name, pts[:, 0], pts[:, 1],
                                               np.full(n_pts, ALTITUDE))
        areafilter.deleteArea(name)
        pts_all[i] = pts
    out.update(poly_vertices=poly_pad, poly_nvert=np.array([len(p_) for p_ in polys]),
               poly_points=pts_all, poly_inside=inside_all, poly_point_kind=kind_all)
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF, help="reference repo (bluesky-gym)")
    ap.add_argument("--out", type=Path, default=REPO / "tests" / "golden")
    ap.add_argument("--kinds", nargs="+", default=["primitives", "onestep", "ma", "sa"],
                    choices=["primitives", "onestep", "ma", "sa", "ma_obs", "sa_obs"])
    ap.add_argument("--obs-every", type=int, default=5,
                    help="kinds ma_obs and sa_obs: keep the observations of each n-th decision")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--policies", nargs="+", default=["straight", "random", "noisy_goal"],
                    choices=["straight", "random", "noisy_goal"])
    ap.add_argument("--ma-agents", nargs="+", type=int, default=[10])
    ap.add_argument("--ma-agents-extra", nargs="*", type=int, default=[20],
                    help="more MA sizes, recorded for the first seed only")
    ap.add_argument("--max-decisions", type=int, default=10**9,
                    help="stop an episode after this number of decisions (for a smoke run)")
    ap.add_argument("--onestep-seconds", type=int, default=120)
    ap.add_argument("--onestep-random", type=int, default=64)
    ap.add_argument("--primitive-scenarios", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(args.ref))
    # pygame (a dependency of the reference repo) gives this warning at import
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import bluesky as bs
    from bluesky_gym.envs.competition_env import CompetitionEnv
    from bluesky_zoo.competition.competition import CompetitionZooEnv

    ver = versions(args.ref)
    t_all = time.perf_counter()
    total_mb = 0.0
    files = []

    def report(path, mb, t0, extra=""):
        nonlocal total_mb
        total_mb += mb
        files.append(path.name)
        print(f"{path.name:44s} {mb:7.2f} MB {time.perf_counter() - t0:7.1f} s {extra}", flush=True)

    # The MA env starts BlueSky and sets DT 1. The first sim step applies it.
    ma_env = None
    rec = None

    def get_ma(n):
        nonlocal ma_env, rec
        if ma_env is not None:
            delete_areas(bs, ma_env)
        ma_env = CompetitionZooEnv(n_agents=n)
        if rec is None:
            rec = SecondRecorder(bs)
        return ma_env

    # also for ma_obs and sa_obs: their episodes must be the same as those of the full run
    if {"primitives", "onestep", "ma_obs", "sa_obs"} & set(args.kinds):
        get_ma(2)                      # starts BlueSky
        ma_env.reset(seed=0)
        ma_env.step({a: np.zeros(2) for a in ma_env.agents})   # applies DT 1
        delete_areas(bs, ma_env)
        assert float(bs.sim.simdt) == 1.0, f"simdt is {bs.sim.simdt}, not 1"

    if "primitives" in args.kinds:
        t0 = time.perf_counter()
        arrays = record_primitives(bs, args.primitive_scenarios)
        path = args.out / "primitives.npz"
        report(path, save(path, {"kind": "primitives", "altitude": ALTITUDE, "versions": ver}, arrays), t0)

    if "onestep" in args.kinds:
        t0 = time.perf_counter()
        arrays = record_onestep(bs, args.onestep_seconds, args.onestep_random)
        path = args.out / "onestep.npz"
        report(path, save(path, {"kind": "onestep", "altitude": ALTITUDE, "versions": ver}, arrays), t0)

    obs_files = []
    if "ma" in args.kinds or "ma_obs" in args.kinds:
        jobs = [(n, s) for n in args.ma_agents for s in args.seeds]
        jobs += [(n, args.seeds[0]) for n in args.ma_agents_extra if n not in args.ma_agents]
        last_n = None
        for n, seed in jobs:
            if n != last_n:
                env = get_ma(n)
                last_n = n
            for pol in args.policies:
                t0 = time.perf_counter()
                arrays = record_ma(bs, rec, env, seed, pol, args.max_decisions,
                                   args.obs_every if "ma_obs" in args.kinds else 0)
                meta = {"kind": "ma", "seed": seed, "policy": pol, "n_agents": n,
                        "params": env_params(env), "versions": ver}
                secs = arrays["lat"].shape[0] - 1
                if "ma_obs" in args.kinds:
                    # the observations and what a test needs to find the same episode
                    keep = ("ids", "actions", "terminated", "truncated", "sc_center")
                    obs_arrays = {k: v for k, v in arrays.items() if k.startswith("obs_") or k in keep}
                    arrays = {k: v for k, v in arrays.items() if not k.startswith("obs_")}
                    path = args.out / f"obs_ma_n{n}_seed{seed}_{pol}.npz"
                    n_files = len(files)
                    report(path, save(path, dict(meta, kind="ma_obs", obs_every=args.obs_every),
                                      obs_arrays), t0, f"{len(obs_arrays['obs_decision'])} records")
                    obs_files.append(files.pop(n_files))
                if "ma" in args.kinds:
                    path = args.out / f"ma_n{n}_seed{seed}_{pol}.npz"
                    report(path, save(path, meta, arrays), t0, f"{secs} sim s")
        delete_areas(bs, env)

    obs_sa_files = []
    if "sa" in args.kinds or "sa_obs" in args.kinds:
        if ma_env is not None:
            delete_areas(bs, ma_env)
        env = CompetitionEnv()
        if rec is None:
            rec = SecondRecorder(bs)
        for seed in args.seeds:
            for pol in args.policies:
                t0 = time.perf_counter()
                arrays = record_sa(bs, rec, env, seed, pol, args.max_decisions,
                                   args.obs_every if "sa_obs" in args.kinds else 0)
                meta = {"kind": "sa", "seed": seed, "policy": pol,
                        "n_intruders": env.n_intruders, "params": env_params(env), "versions": ver}
                secs = arrays["lat"].shape[0] - 1
                if "sa_obs" in args.kinds:
                    keep = ("ids", "actions", "terminated", "truncated", "sc_center")
                    obs_arrays = {k: v for k, v in arrays.items() if k.startswith("obs_") or k in keep}
                    arrays = {k: v for k, v in arrays.items() if not k.startswith("obs_")}
                    path = args.out / f"obs_sa_seed{seed}_{pol}.npz"
                    n_files = len(files)
                    report(path, save(path, dict(meta, kind="sa_obs", obs_every=args.obs_every),
                                      obs_arrays), t0, f"{len(obs_arrays['obs_decision'])} records")
                    obs_sa_files.append(files.pop(n_files))
                if "sa" in args.kinds:
                    path = args.out / f"sa_seed{seed}_{pol}.npz"
                    report(path, save(path, meta, arrays), t0, f"{secs} sim s")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, listed in (("manifest.json", files), ("manifest_obs.json", obs_files),
                         ("manifest_obs_sa.json", obs_sa_files)):
        if listed:                       # a run of one kind keeps the manifest of the other
            (args.out / name).write_text(json.dumps(
                {"versions": ver, "files": listed,
                 "args": {k: str(v) for k, v in vars(args).items()}}, indent=2))
    print(f"total: {total_mb:.1f} MB, {time.perf_counter() - t_all:.1f} s, out: {args.out}")


if __name__ == "__main__":
    main()
