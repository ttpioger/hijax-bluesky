"""Record episodes of the other BlueSky Gym environments, and measure their size (plan steps P2b, P3).

Run this script with the Python of the reference repo (it has BlueSky):

    cd ~/PycharmProjects/hijax-bluesky
    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_golden_gym.py --envs sector_cr

The script does not import JAX or this package. Each environment runs in its own
process, because ``DT`` is a global value of BlueSky and each environment sets it.

Output:

- ``<out>/<env>_seed<s>_<policy>.npz``: one episode. One state per simulator
  update (not per decision), all aircraft. The default ``<out>`` is not
  ``tests/golden``: the file format of each environment is fixed in its own
  plan step, and the size decision comes first.
- ``results/<name>.json``: per file the updates, the aircraft, the bytes per
  array group, and the size with a stronger lossless compression (LZMA).
- ``tests/golden/resets_vertical_cr.npz`` (only with ``--reset-seeds``): the start state of
  vertical_cr for seeds where a random draw is at the edge of its range.
- ``tests/golden/primitives2.npz`` (only with ``--primitives2``): the compiled
  ``geo.qdrdist``, ``geo.kwikdist`` and ``geo.kwikpos`` of BlueSky on point
  pairs, and the A320 values of OpenAP (``perf_*``).

Episode rules:

- The reference environments draw their scenario from the global ``np.random``
  (merge: ``random``). The script seeds both with the episode seed before ``reset``.
- The script calls ``bs.traf.reset()`` before each ``reset``. plan_waypoint and
  descent do not, so without this call an episode can start with the aircraft of
  the episode before. ``--no-traf-reset`` leaves the call out (to compare).
- Policies: ``zero`` (all actions 0), ``random`` (uniform in [-1, 1], own generator),
  ``goal`` (single agent, environments with ``wpt_lat``: the first action value turns the
  aircraft to the nearest waypoint that it did not reach; the other values are random),
  ``turn`` (single agent: the first action value is 1 and the others are 0, so the aircraft
  flies circles; in sector_cr it stays in the sector until the step limit), and, for merge
  only, ``runway`` (fix, then runway, full speed) and ``slow`` (full deceleration). For descent
  and vertical_cr only: ``down`` and ``up`` (action -1 and +1), ``land`` (target altitude, descent
  below 1,000 ft, go-around, then a descent to the end; an even seed aims at 0 m before the runway,
  an odd seed at 40 m at the runway) and ``double`` (each decision +2 or -2, random sign: above the
  action space, the reference does not clip).
- The records of descent and vertical_cr hold one more field, ``swaltsel`` (False: the aircraft
  captures or holds the selected altitude). BlueSky computes it in the update, so row 0 is NaN.
- ``sector_cr_ma`` is the PettingZoo environment ``bluesky_zoo/sector_cr``. It has no time
  limit, so its episodes stop after ``--zoo-decisions`` decisions (or when all agents are out).
  Its arrays: ``obs[decision + 1, agent, 24]``, ``rewards[decision, agent]``,
  ``terminated``, ``truncated`` ``[decision, agent]``, ``info_<key>[decision + 1]`` (the info
  is the same for each agent).

All arrays are float64 unless the name says otherwise. NaN = no value.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from record_golden import (DEFAULT_REF, PERF_FIELDS, REPO, STATE_FIELDS, save, snapshot,
                           stack_snapshots, versions)

ENV_IDS = {
    "plan_waypoint": "PlanWaypointEnv-v0",
    "static_obstacle": "StaticObstacleEnv-v0",
    "sector_cr": "SectorCREnv-v0",
    "horizontal_cr": "HorizontalCREnv-v0",
    "merge": "MergeEnv-v0",
    "descent": "DescentEnv-v0",
    "vertical_cr": "VerticalCREnv-v0",
}
ZOO_ENVS = ("sector_cr_ma",)
# Environments whose ``reset`` makes ``wpt_lat`` (the policy ``goal`` needs it). The attribute does
# not exist before the first ``reset``, so the name decides, not ``hasattr``.
GOAL_ENVS = ("plan_waypoint", "static_obstacle", "horizontal_cr", "merge")

# fields of the vertical motion and of the route switches
VERTICAL_FIELDS = {
    "vs": lambda bs: bs.traf.vs,
    "selalt": lambda bs: bs.traf.selalt,
    "selvs": lambda bs: bs.traf.selvs,
    "swvnav": lambda bs: bs.traf.swvnav,
    "ap_alt": lambda bs: bs.traf.ap.alt,
    "ap_vs": lambda bs: bs.traf.ap.vs,
    "tgt_alt": lambda bs: bs.traf.aporasas.alt,
    "tgt_vs": lambda bs: bs.traf.aporasas.vs,
}
FIELDS = {**STATE_FIELDS, **PERF_FIELDS, **VERTICAL_FIELDS}
# These route fields are needed only by merge. Keep them out of the records of
# the older tasks so their array sets do not move.
MERGE_FIELDS = {
    "swlastwp": lambda bs: bs.traf.actwp.swlastwp,
    "turndist": lambda bs: bs.traf.actwp.turndist,
    "curlegdir": lambda bs: bs.traf.actwp.curlegdir,
}
# The capture flag, only for the two tasks with vertical motion. It has no value before the first
# update (``AFTER_UPDATE``): row 0 is NaN.
VERTICAL_ENVS = ("descent", "vertical_cr")
VERTICAL_POLICIES = ("down", "up", "land", "double")
ALTSEL_FIELDS = {"swaltsel": lambda bs: bs.traf.swaltsel}
AFTER_UPDATE = tuple(ALTSEL_FIELDS)
GROUPS = {
    "state": {"alive", *STATE_FIELDS},
    "perf": set(PERF_FIELDS),
    "vertical": set(VERTICAL_FIELDS),
}

A320_NAMES = (
    "mass", "Sref", "engnum", "engthrmax", "engbpr", "ff_coeff_a", "ff_coeff_b", "ff_coeff_c",
    "vminto", "vmaxto", "vminic", "vmaxic", "vminer", "vmaxer", "vminap", "vmaxap",
    "vminld", "vmaxld", "mmo", "hmax", "vsmax", "vsmin", "axmax",
    "cd0_clean", "k_clean", "cd0_to", "k_to", "cd0_ld", "k_ld", "delta_cd_gear", "cd0", "k",
)


# --------------------------------------------------------------------------
# episodes
# --------------------------------------------------------------------------
class UpdateRecorder:
    """Records one state per simulator update through a patch of ``bs.sim.step``."""

    def __init__(self, bs):
        self.bs = bs
        self.active = False
        self._orig_step = bs.sim.step
        bs.sim.step = self._step

    def begin(self, ids, fields=None):
        self.ids = list(ids)
        self.fields = FIELDS if fields is None else fields
        first = {k: get for k, get in self.fields.items() if k not in AFTER_UPDATE}
        self.snaps = [snapshot(self.bs, self.ids, first)]
        self.snaps[0].update({k: np.full(len(self.ids), np.nan) for k in self.fields if k in AFTER_UPDATE})
        self.simt = [float(self.bs.sim.simt)]
        self.simdt = [np.nan]
        self.new_ids = set()
        self.active = True

    @property
    def update(self):
        return len(self.snaps) - 1

    def _step(self, *args, **kwargs):
        out = self._orig_step(*args, **kwargs)
        if self.active:
            self.snaps.append(snapshot(self.bs, self.ids, self.fields))
            self.simt.append(float(self.bs.sim.simt))
            self.simdt.append(float(self.bs.sim.simdt))
            self.new_ids |= set(self.bs.traf.id) - set(self.ids)
        return out

    def end(self):
        self.active = False
        out = stack_snapshots(self.snaps)
        out["simt"] = np.array(self.simt)
        out["simdt"] = np.array(self.simdt)
        return out


def padded(value):
    """Give a NaN-padded array and the lengths for a list of arrays of different length, else None.

    Example: the polygons of static_obstacle, ``[polygon][vertex][lat, lon]``.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return None
    try:
        items = [np.asarray(v, dtype=float) for v in value]
    except Exception:
        return None
    if any(i.ndim == 0 for i in items) or len({i.shape[1:] for i in items}) != 1:
        return None
    out = np.full((len(items), max(len(i) for i in items)) + items[0].shape[1:], np.nan)
    for k, item in enumerate(items):
        out[k, :len(item)] = item
    return out, np.array([len(i) for i in items])


def env_attributes(base):
    """Give the numeric attributes of the environment as ``env_<name>`` arrays, and the names left out.

    A list of arrays of different length gives ``env_<name>`` (padded with NaN) and ``env_<name>_n``.
    """
    out, left_out = {}, []
    for key, value in vars(base).items():
        if value is None or isinstance(value, (str, bool)) or callable(value):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")      # a ragged list is not an array
                arr = np.asarray(value, dtype=float)
        except Exception:
            pad = padded(value)
            if pad is not None and pad[0].size <= 4096:
                out[f"env_{key.lstrip('_')}"], out[f"env_{key.lstrip('_')}_n"] = pad
            else:
                left_out.append(key)
            continue
        if arr.size <= 4096:
            out[f"env_{key.lstrip('_')}"] = arr
        else:
            left_out.append(key)
    return out, left_out


def module_constants(base):
    module = sys.modules[type(base).__module__]
    out = {}
    for key, value in vars(module).items():
        if key.isupper() and isinstance(value, (int, float, str, tuple, list)):
            out[key] = value
        elif key.isupper() and isinstance(value, np.ndarray) and value.size <= 16:
            out[key] = value.tolist()
    return out


def pack(records, prefix):
    """Give ``<prefix>_<key>[record, ...]`` from a list of dicts of numbers or arrays."""
    out = {}
    for key in records[0]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")     # the mean of no values is NaN
                out[f"{prefix}_{key}"] = np.array(
                    [np.asarray(r.get(key, np.nan), dtype=float) for r in records])
        except (TypeError, ValueError):
            pass                                    # not a number
    return out


def goal_action(bs, base, rng, shape):
    """Give the action of the policy ``goal``: turn to the nearest waypoint that is not reached."""
    act = rng.uniform(-1.0, 1.0, shape)
    lat, lon, hdg = bs.traf.lat[0], bs.traf.lon[0], bs.traf.hdg[0]
    if np.asarray(base.wpt_reach).ndim == 0:
        # Merge has one scalar target, not a list of waypoints.
        if base.wpt_reach == 0:
            target_lat, target_lon = base.wpt_lat, base.wpt_lon
        else:
            target_lat, target_lon = base.rwy_lat, base.rwy_lon
        pairs = [bs.tools.geo.kwikqdrdist(lat, lon, target_lat, target_lon)]
    else:
        todo = [k for k, r in enumerate(base.wpt_reach) if r != 1] or [0]
        pairs = [bs.tools.geo.kwikqdrdist(lat, lon, base.wpt_lat[k], base.wpt_lon[k]) for k in todo]
    qdr = min(pairs, key=lambda pair: pair[1])[0]
    d_heading = sys.modules[type(base).__module__].D_HEADING
    act[0] = np.clip(((qdr - hdg + 180) % 360 - 180) / d_heading, -1.0, 1.0)
    return act


def merge_action(bs, base, policy, rng, shape):
    """The two merge-only recorder policies.

    ``runway`` turns to the fix, then to the runway after the fix is reached,
    and always asks for full speed. ``slow`` keeps the heading and asks for
    full deceleration, which exercises the lower CAS limit.
    """
    if policy == "slow":
        act = np.zeros(shape)
        act[1] = -1.0
        return act
    act = rng.uniform(-1.0, 1.0, shape)
    lat, lon = bs.traf.lat[0], bs.traf.lon[0]
    hdg = bs.traf.hdg[0]
    if base.wpt_reach == 0:
        target_lat, target_lon = base.wpt_lat, base.wpt_lon
    else:
        target_lat, target_lon = base.rwy_lat, base.rwy_lon
    qdr, _ = bs.tools.geo.kwikqdrdist(lat, lon, target_lat, target_lon)
    d_heading = sys.modules[type(base).__module__].D_HEADING
    act[0] = np.clip(((qdr - hdg + 180) % 360 - 180) / d_heading, -1.0, 1.0)
    act[1] = 1.0
    return act


class VerticalPolicy:
    """The recorder policies of descent and vertical_cr. ``land`` has a memory: one object per episode."""

    LOW, HIGH = 250.0, 700.0         # m: go around below LOW (1,000 ft is 304.8 m), stop the climb above HIGH
    DECISION = 30.0                  # s
    SCALE = 12.5                     # m/s of action 1

    def __init__(self, policy, seed):
        self.policy, self.aim = policy, 0.0 if seed % 2 == 0 else 40.0
        self.stage, self.k = "target", 0

    def value(self, bs, base, rng):
        if self.policy in ("down", "up"):
            return -1.0 if self.policy == "down" else 1.0
        if self.policy == "double":
            return 2.0 if rng.uniform() < 0.5 else -2.0
        alt, tas = bs.traf.alt[0], bs.traf.tas[0]
        self.k += 1
        if self.stage == "target" and self.k > 8:
            self.stage = "descent"
        if self.stage == "descent" and alt < self.LOW:
            self.stage = "climb"
        if self.stage == "climb" and alt > self.HIGH:
            self.stage = "final"
        if self.stage == "target":
            return float(np.clip((base.target_alt - alt) / self.DECISION / self.SCALE, -1.0, 1.0))
        if self.stage == "descent":
            return -0.7
        if self.stage == "climb":
            return 0.6
        # final: the vertical speed that gives the aim altitude at the runway (0 m: a little before it)
        seconds = max(base.runway_distance * 1000.0 / tas - (0.0 if self.aim else 60.0), self.DECISION)
        return float(np.clip((self.aim - alt) / seconds / self.SCALE, -1.0, 1.0))


def record_zoo_episode(bs, rec, env, seed, policy, max_decisions):
    """Record one episode of the PettingZoo environment sector_cr."""
    bs.traf.reset()
    np.random.seed(seed)
    random.seed(seed)
    obs, info = env.reset(seed=seed)
    attrs, left_out = env_attributes(env)
    names = list(env.possible_agents)
    rec.begin(bs.traf.id)
    rng = np.random.default_rng(30_000 + seed)
    row = lambda d: np.array([np.asarray(d[a], dtype=float) for a in names])
    obs_records, info_records = [row(obs)], [info[names[0]]]
    actions, rewards, term, trunc, end_update = [], [], [], [], []
    while env.agents and len(actions) < max_decisions:
        act = np.zeros((len(names), 2)) if policy == "zero" else rng.uniform(-1.0, 1.0, (len(names), 2))
        obs, rew, ter, tru, info = env.step({a: act[i].copy() for i, a in enumerate(names)})
        end_update.append(rec.update)
        obs_records.append(row(obs))
        info_records.append(info[names[0]])
        actions.append(act)
        rewards.append(row(rew))
        term.append(row(ter).astype(bool))
        trunc.append(row(tru).astype(bool))
    arrays = rec.end()
    if rec.new_ids:
        raise RuntimeError(f"aircraft created after the reset: {sorted(rec.new_ids)}")
    arrays.update(attrs)
    arrays.update(pack(info_records, "info"))
    arrays.update(
        obs=np.array(obs_records), ids=np.array(rec.ids), actions=np.array(actions),
        rewards=np.array(rewards), terminated=np.array(term), truncated=np.array(trunc),
        decision_end_update=np.array(end_update))
    meta = {"attributes_left_out": left_out, "constants": module_constants(env),
            "agents": names, "max_decisions": max_decisions}
    return arrays, meta


def record_episode(bs, rec, env, seed, policy, max_decisions, traf_reset=True, merge=False,
                   vertical=False):
    if traf_reset:
        bs.traf.reset()
    np.random.seed(seed)
    random.seed(seed)
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    attrs, left_out = env_attributes(base)
    more = MERGE_FIELDS if merge else ALTSEL_FIELDS if vertical else {}
    rec.begin(bs.traf.id, {**FIELDS, **more})
    vertical_policy = VerticalPolicy(policy, seed) if policy in VERTICAL_POLICIES else None
    rng = np.random.default_rng(30_000 + seed)
    shape = env.action_space.shape
    obs_records, info_records = [obs], [info]
    actions, rewards, term, trunc, end_update = [], [], [], [], []
    done = False
    while not done and len(actions) < max_decisions:
        if policy == "goal":
            act = goal_action(bs, base, rng, shape)
        elif policy in ("runway", "slow") and merge:
            act = merge_action(bs, base, policy, rng, shape)
        elif vertical_policy is not None:
            act = np.full(shape, vertical_policy.value(bs, base, rng))
        elif policy == "turn":
            act = np.zeros(shape)
            act[0] = 1.0
        else:
            act = np.zeros(shape) if policy == "zero" else rng.uniform(-1.0, 1.0, shape)
        obs, rew, ter, tru, info = env.step(act.copy())
        end_update.append(rec.update)
        obs_records.append(obs)
        info_records.append(info)
        actions.append(act)
        rewards.append(float(rew))
        term.append(bool(ter))
        trunc.append(bool(tru))
        done = ter or tru
    arrays = rec.end()
    if rec.new_ids:
        raise RuntimeError(f"aircraft created after the reset: {sorted(rec.new_ids)}")
    if isinstance(obs_records[0], dict):
        keys = list(obs_records[0])
        if any(list(o) != keys for o in obs_records[1:]):
            raise RuntimeError("observation keys changed during the episode")
    arrays.update(attrs)
    arrays.update(pack(obs_records, "obs") if isinstance(obs_records[0], dict)
                  else {"obs": np.array(obs_records, dtype=float)})
    arrays.update(pack(info_records, "info"))
    if merge:
        # pack() intentionally keeps the old float64 record format. Preserve
        # the reference dtypes separately (notably faf_reached: int64).
        arrays["obs_keys"] = np.array(list(obs_records[0]))
        for key in obs_records[0]:
            arrays[f"obs_dtype_{key}"] = np.array(
                [np.asarray(o[key]).dtype.str for o in obs_records])
    arrays.update(
        ids=np.array(rec.ids), actions=np.array(actions), rewards=np.array(rewards),
        terminated=np.array(term), truncated=np.array(trunc),
        decision_end_update=np.array(end_update))
    meta = {"attributes_left_out": left_out, "constants": module_constants(base),
            "action_low": np.asarray(env.action_space.low, dtype=float).tolist(),
            "action_high": np.asarray(env.action_space.high, dtype=float).tolist()}
    return arrays, meta


def record_resets(args):
    """Write ``resets_vertical_cr.npz``: the start of vertical_cr for ``--reset-seeds``, with no flight.

    ``next_draw``: the next ``np.random.rand()`` after the reset.
    """
    bs = start_bluesky(args.ref)
    import gymnasium as gym
    import bluesky_gym
    bluesky_gym.register_envs()
    env = gym.make(ENV_IDS["vertical_cr"], disable_env_checker=True)
    rows = []
    for seed in args.reset_seeds:
        bs.traf.reset()
        np.random.seed(seed)
        random.seed(seed)
        env.reset(seed=seed)
        rows.append({**{k: np.array(getattr(bs.traf, k)) for k in ("lat", "lon", "hdg", "cas", "alt", "vs")},
                     "target_alt": np.array([env.unwrapped.target_alt], dtype=float),
                     "next_draw": np.random.rand()})
    arrays = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    path = args.golden / "resets_vertical_cr.npz"
    save(path, {"kind": "resets", "env": "vertical_cr", "versions": versions(args.ref)},
         {"seeds": np.array(args.reset_seeds), **arrays})
    print(f"{path}: {len(rows)} resets, {path.stat().st_size} bytes")
    return 0


# --------------------------------------------------------------------------
# size
# --------------------------------------------------------------------------
def group_of(name):
    for group, names in GROUPS.items():
        if name in names:
            return group
    return "obs" if name.startswith("obs") else "other"


def lzma_bytes(arrays):
    """Give the size of the arrays in one ``.npz`` with LZMA compression (``np.load`` reads it)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_LZMA) as z:
        for key, value in arrays.items():
            with z.open(key + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(value), allow_pickle=False)
    return buf.tell()


def size_row(path):
    """Give the sizes of one ``.npz`` file: on disk, raw, per array group, and with LZMA."""
    row = {"file": path.name, "bytes": path.stat().st_size, "raw_bytes": 0,
           "group_bytes": {}, "group_raw_bytes": {}}
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            group = group_of(item.filename.removesuffix(".npy"))
            row["raw_bytes"] += item.file_size
            row["group_bytes"][group] = row["group_bytes"].get(group, 0) + item.compress_size
            row["group_raw_bytes"][group] = row["group_raw_bytes"].get(group, 0) + item.file_size
    with np.load(path) as d:
        arrays = {k: d[k] for k in d.files}
    t0 = time.perf_counter()
    row["lzma_bytes"] = lzma_bytes(arrays)
    row["lzma_seconds"] = time.perf_counter() - t0
    if "lat" in arrays and arrays["lat"].ndim == 2:
        row["updates"] = int(arrays["lat"].shape[0] - 1)
        row["aircraft"] = int(arrays["lat"].shape[1])
    return row


# --------------------------------------------------------------------------
# workers (one process each)
# --------------------------------------------------------------------------
def start_bluesky(ref):
    sys.path.insert(0, str(ref))
    # pygame (a dependency of the reference repo) gives this warning at import
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import bluesky as bs
    return bs


def work_env(name, args):
    bs = start_bluesky(args.ref)
    zoo = name in ZOO_ENVS
    if zoo:
        from bluesky_zoo.sector_cr.sector_cr import SectorCR
        env = SectorCR()
    else:
        import gymnasium as gym
        import bluesky_gym
        bluesky_gym.register_envs()
        env = gym.make(ENV_IDS[name], disable_env_checker=True)
    rec = UpdateRecorder(bs)
    ver = versions(args.ref)
    rows = []
    for seed in args.seeds:
        for policy in args.policies:
            if policy == "goal" and name not in GOAL_ENVS:
                continue
            if policy == "turn" and zoo:
                continue
            if policy in ("runway", "slow") and name != "merge":
                raise ValueError(f"policy {policy!r} is only for merge")
            if policy in VERTICAL_POLICIES and name not in VERTICAL_ENVS:
                raise ValueError(f"policy {policy!r} is only for {VERTICAL_ENVS}")
            t0 = time.perf_counter()
            if zoo:
                arrays, meta = record_zoo_episode(bs, rec, env, seed, policy,
                                                  min(args.max_decisions, args.zoo_decisions))
                meta.update(kind="zoo", env=name, seed=seed, policy=policy,
                            traf_reset_before_episode=True, versions=ver)
            else:
                arrays, meta = record_episode(bs, rec, env, seed, policy, args.max_decisions,
                                              not args.no_traf_reset, merge=name == "merge",
                                              vertical=name in VERTICAL_ENVS)
                meta.update(kind="gym", env=name, env_id=ENV_IDS[name], seed=seed, policy=policy,
                            traf_reset_before_episode=not args.no_traf_reset, versions=ver)
            seconds = time.perf_counter() - t0
            path = args.out / f"{args.prefix}{name}_seed{seed}_{policy}.npz"
            save(path, meta, arrays)
            dt = arrays["simdt"][1:]
            row = size_row(path)
            row.update(env=name, seed=seed, policy=policy, decisions=int(len(arrays["actions"])),
                       record_seconds=seconds,
                       simdt_min=float(dt.min()), simdt_max=float(dt.max()),
                       terminated=bool(np.any(arrays["terminated"][-1])),
                       truncated=bool(np.any(arrays["truncated"][-1])),
                       total_reward=float(arrays["rewards"].sum()))
            rows.append(row)
            print(f"{path.name:36s} {row['bytes'] / 1e6:6.2f} MB  {row['updates']:5d} updates  "
                  f"{row['aircraft']:2d} aircraft  dt {row['simdt_min']:g}  {seconds:6.1f} s",
                  flush=True)
    (args.out / f"rows_{name}.json").write_text(json.dumps(rows))


def bluesky_pairs(fn, *cols):
    """Call a BlueSky geo function on arrays. Element by element if it takes no arrays."""
    try:
        out = fn(*cols)
        out = [np.asarray(o, dtype=float).reshape(-1) for o in out] if isinstance(out, tuple) \
            else [np.asarray(out, dtype=float).reshape(-1)]
        if all(len(o) == len(cols[0]) for o in out):
            return out, "arrays"
    except Exception:
        pass
    rows = [np.atleast_1d(np.asarray(fn(*(float(c[i]) for c in cols)), dtype=float)).reshape(-1)
            for i in range(len(cols[0]))]
    return list(np.array(rows).T), "element by element"


def work_primitives2(args):
    bs = start_bluesky(args.ref)
    if bs.sim is None:
        bs.init(mode="sim", detached=True)
    geo = bs.tools.geo
    rng = np.random.default_rng(3)

    # point pairs: near the sector at three scales, the whole globe, across the equator
    n_near, n_globe, n_equator = 2000, 500, 200
    lata = np.concatenate([52.0 + rng.uniform(-3, 3, n_near), rng.uniform(-80, 80, n_globe),
                           rng.uniform(-5, 0, n_equator)])
    lona = np.concatenate([4.0 + rng.uniform(-5, 5, n_near), rng.uniform(-180, 180, n_globe),
                           rng.uniform(-10, 10, n_equator)])
    scale = rng.choice([1.0, 1e-3, 1e-6], n_near)
    latb = np.concatenate([lata[:n_near] + rng.uniform(-3, 3, n_near) * scale,
                           rng.uniform(-80, 80, n_globe), rng.uniform(0, 5, n_equator)])
    lonb = np.concatenate([lona[:n_near] + rng.uniform(-5, 5, n_near) * scale,
                           rng.uniform(-180, 180, n_globe), rng.uniform(-10, 10, n_equator)])
    kind = np.concatenate([np.zeros(n_near), np.ones(n_globe), np.full(n_equator, 2)]).astype(np.int8)
    latb[:10], lonb[:10] = lata[:10], lona[:10]                              # zero distance
    lata[10:15], lona[10:15], latb[10:15], lonb[10:15] = 52.0, 179.9, 52.1, -179.9   # wrap at 180
    (qdr, dist), how = bluesky_pairs(geo.qdrdist, lata, lona, latb, lonb)
    (kdist,), how_kd = bluesky_pairs(geo.kwikdist, lata, lona, latb, lonb)

    # position from bearing and distance
    n = 2000
    plat = np.concatenate([52.0 + rng.uniform(-3, 3, n), rng.uniform(-80, 80, 500)])
    plon = np.concatenate([4.0 + rng.uniform(-5, 5, n), rng.uniform(-180, 180, 500)])
    pqdr = rng.uniform(-360.0, 720.0, n + 500)
    pdist = rng.uniform(0.0, 300.0, n + 500) * rng.choice([1.0, 1e-3], n + 500)
    (plat2, plon2), how_kp = bluesky_pairs(geo.kwikpos, plat, plon, pqdr, pdist)

    arrays = dict(
        geo2_lata=lata, geo2_lona=lona, geo2_latb=latb, geo2_lonb=lonb, geo2_kind=kind,
        geo2_qdr=qdr, geo2_dist_nm=dist, geo2_kwikdist_nm=kdist,
        pos_lat=plat, pos_lon=plon, pos_qdr=pqdr, pos_dist_nm=pdist,
        pos_lat2=plat2, pos_lon2=plon2)

    # A320 values of OpenAP, from one aircraft
    bs.traf.reset()
    bs.traf.cre("P000", actype="A320", aclat=52.0, aclon=4.0, achdg=0.0, acspd=150.0, acalt=350.0)
    perf, missing = bs.traf.perf, []
    for name in A320_NAMES:
        if hasattr(perf, name):
            arrays[f"perf_{name}"] = np.asarray(getattr(perf, name), dtype=float)
        else:
            missing.append(name)
    bs.traf.reset()

    meta = {"kind": "primitives2", "versions": versions(args.ref),
            "qdrdist_function": f"{type(geo.qdrdist).__name__} of {getattr(geo.qdrdist, '__module__', None)}",
            "kwikpos_function": f"{type(geo.kwikpos).__name__} of {getattr(geo.kwikpos, '__module__', None)}",
            "calls": {"qdrdist": how, "kwikdist": how_kd, "kwikpos": how_kp},
            "perf_names_not_found": missing, "performance_model": type(perf).__name__}
    path = args.golden / "primitives2.npz"
    mb = save(path, meta, arrays)
    print(f"{path.name:36s} {mb:6.2f} MB  qdrdist: {meta['qdrdist_function']}, {how}; "
          f"perf names not found: {missing}", flush=True)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF, help="reference repo (bluesky-gym)")
    ap.add_argument("--out", type=Path, default=REPO / "scratch" / "golden_gym",
                    help="folder of the episode files")
    ap.add_argument("--golden", type=Path, default=REPO / "tests" / "golden",
                    help="folder of primitives2.npz and of the present golden files")
    ap.add_argument("--envs", nargs="*", default=["sector_cr"],
                    choices=list(ENV_IDS) + list(ZOO_ENVS))
    ap.add_argument("--prefix", default="", help="start of each episode file name")
    ap.add_argument("--zoo-decisions", type=int, default=60,
                    help="decisions of one episode of sector_cr_ma (it has no time limit)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--policies", nargs="+", default=["zero", "random"],
                    choices=["zero", "random", "goal", "turn", "runway", "slow", *VERTICAL_POLICIES])
    ap.add_argument("--max-decisions", type=int, default=10**9,
                    help="stop an episode after this number of decisions (for a smoke run)")
    ap.add_argument("--no-traf-reset", action="store_true",
                    help="do not call bs.traf.reset() before each reset (the plain reference flow)")
    ap.add_argument("--reset-seeds", nargs="+", type=int, default=None,
                    help="only write tests/golden/resets_vertical_cr.npz for these seeds")
    ap.add_argument("--primitives2", action="store_true", help="write tests/golden/primitives2.npz")
    ap.add_argument("--measure-present", action="store_true",
                    help="also give the LZMA size of the present files in --golden")
    ap.add_argument("--name", default="golden_size_p2b", help="results/<name>.json")
    ap.add_argument("--workers", type=int, default=6, help="processes at the same time")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.reset_seeds:
        return record_resets(args)
    if args.worker == "primitives2":
        return work_primitives2(args)
    if args.worker:
        return work_env(args.worker, args)

    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    jobs = list(args.envs) + (["primitives2"] if args.primitives2 else [])
    base = [sys.executable, __file__, "--ref", str(args.ref), "--out", str(args.out),
            "--golden", str(args.golden), "--max-decisions", str(args.max_decisions),
            "--seeds", *map(str, args.seeds), "--policies", *args.policies,
            "--prefix", args.prefix, "--zoo-decisions", str(args.zoo_decisions)]
    base += ["--no-traf-reset"] if args.no_traf_reset else []
    one_thread = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in args.envs:
        (args.out / f"rows_{name}.json").unlink(missing_ok=True)

    def run(job):
        done = subprocess.run(base + ["--worker", job], env=one_thread, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return job, done.returncode, done.stdout

    failed = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for job, code, text in pool.map(run, jobs):
            lines = text.strip().splitlines()
            print("\n".join(lines if code else [ln for ln in lines if ".npz" in ln]), flush=True)
            if code:
                failed[job] = lines[-1] if lines else f"exit code {code}"

    rows = []
    for name in args.envs:
        path = args.out / f"rows_{name}.json"
        if path.exists():
            rows += json.loads(path.read_text())
            path.unlink()
    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "failed": failed, "files": rows,
               "per_env": {}}
    for name in args.envs:
        mine = [r for r in rows if r["env"] == name]
        if mine:
            summary["per_env"][name] = {
                "files": len(mine),
                "bytes": sum(r["bytes"] for r in mine),
                "lzma_bytes": sum(r["lzma_bytes"] for r in mine),
                "raw_bytes": sum(r["raw_bytes"] for r in mine),
                "updates": [r["updates"] for r in mine],
                "aircraft": [r["aircraft"] for r in mine],
                "group_bytes": {g: sum(r["group_bytes"].get(g, 0) for r in mine)
                                for g in ("state", "perf", "vertical", "obs", "other")},
                "record_seconds": sum(r["record_seconds"] for r in mine),
            }
    if args.measure_present:
        present = [size_row(p) for p in sorted(args.golden.glob("*.npz"))]
        summary["present_golden"] = {
            "files": len(present), "bytes": sum(r["bytes"] for r in present),
            "lzma_bytes": sum(r["lzma_bytes"] for r in present),
            "raw_bytes": sum(r["raw_bytes"] for r in present),
            "lzma_seconds": sum(r["lzma_seconds"] for r in present)}
    summary["seconds"] = time.perf_counter() - t_all
    out = REPO / "results" / f"{args.name}.json"
    out.write_text(json.dumps(summary, indent=1))
    for name, s in summary["per_env"].items():
        print(f"{name:16s} {s['files']} files  {s['bytes'] / 1e6:6.2f} MB  "
              f"LZMA {s['lzma_bytes'] / 1e6:6.2f} MB  raw {s['raw_bytes'] / 1e6:6.2f} MB")
    if "present_golden" in summary:
        p = summary["present_golden"]
        print(f"present golden   {p['files']} files  {p['bytes'] / 1e6:6.2f} MB  "
              f"LZMA {p['lzma_bytes'] / 1e6:6.2f} MB  raw {p['raw_bytes'] / 1e6:6.2f} MB")
    print(f"failed: {failed}" if failed else "failed: none")
    print(f"{summary['seconds']:.1f} s, summary: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
