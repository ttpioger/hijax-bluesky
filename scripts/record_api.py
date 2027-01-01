"""Record how the BlueSky Gym environments look to a user script (plan step P6).

Run this script with the Python of the reference repo (it has BlueSky):

    cd ~/PycharmProjects/hijax-bluesky
    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_api.py

The script does not import JAX or this package. Each case of ``CASES`` runs in its own process
(``DT`` is a global value of BlueSky). Output: ``tests/golden/api_<case>.npz``. ``tests/test_api.py``
runs the same calls on ``hijax_bluesky.gym`` and ``hijax_bluesky.zoo``.

A file holds, as JSON in ``_meta``: the registered spec, the signature, the spaces in key order, and the
types of all returned values. Per sequence of episodes, as arrays ``<sequence>/<episode>/<name>``:

- the start: ``lat``, ``lon``, ``hdg``, ``cas``, ``alt``, ``vs`` of each aircraft, the attributes of the
  environment (``env_*``), and for the competition the scenario object (JSON);
- a checksum of the global ``numpy.random`` and ``random`` streams after the reset;
- the actions, rewards, end flags and infos of each decision, and the observation of the reset, of
  decisions 1 to 5 and of the last decision (``obs_rows``).

Sequences:

- ``full_<seed>``: ``random.seed(seed)``, ``np.random.seed(seed)``, ``env.reset(seed=seed)``, then ``env.reset()``
  for the next episodes. Each episode flies to its end.
- ``global_<seed>``: the two global seeds only, and ``env.reset()`` for each episode. Each episode is cut
  after 2 decisions by the step limit. Not for the competition: it draws from its own generator.
- ``limit_<n>``: merge and horizontal_cr with ``gym.make(id, max_episode_steps=n)``, action 0, at most
  ``MAX_LIMIT_DECISIONS`` decisions.

``rng_moved`` counts the decisions in which BlueSky took a number of a global stream.
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from record_golden import DEFAULT_REF, REPO, versions
from record_golden_gym import env_attributes, goal_action, start_bluesky

SEEDS = (3, 11, 5724)
EPISODES = 3
FIRST_ROWS = 5                  # the observation is stored for the reset and these decisions, and the last one
MAX_LIMIT_DECISIONS = 90
LIMITS = (70, -1)
START = ("lat", "lon", "hdg", "cas", "alt", "vs")

# case -> (Gymnasium id or PettingZoo name, arguments)
CASES = {
    "descent": ("DescentEnv-v0", {}),
    "plan_waypoint": ("PlanWaypointEnv-v0", {}),
    "horizontal_cr": ("HorizontalCREnv-v0", {}),
    "vertical_cr": ("VerticalCREnv-v0", {}),
    "sector_cr": ("SectorCREnv-v0", {}),
    "sector_cr_uniform": ("SectorCREnv-v0", {"ac_density_mode": "uniform"}),
    "static_obstacle": ("StaticObstacleEnv-v0", {}),
    "merge": ("MergeEnv-v0", {}),
    "competition": ("CompetitionEnv-v0", {"episode_time_limit": 600.0}),
    "zoo_competition": ("competition_v0", {"episode_time_limit": 600.0}),
    "zoo_sector_cr": ("sector_cr_v0", {}),
    "zoo_sector_cr_5": ("sector_cr_v0", {"n_agents": 5}),
}


def stream_checksum():
    """Give a checksum of the state of the two global random streams."""
    kind, keys, pos, *_ = np.random.get_state()
    return hashlib.sha256(repr((kind, keys.tolist(), pos, random.getstate()[:2])).encode()).hexdigest()


def type_name(value):
    if isinstance(value, np.ndarray):
        return f"array {value.dtype}{list(value.shape)}"
    return type(value).__name__


def space_of(space):
    """Give a space as JSON values. A ``Dict`` space gives a list of pairs (the key order counts)."""
    if hasattr(space, "spaces"):
        return [[key, space_of(sub)] for key, sub in space.spaces.items()]
    return {"type": type(space).__name__, "shape": list(space.shape), "dtype": str(space.dtype),
            "low": sorted({repr(float(v)) for v in np.ravel(space.low)}),
            "high": sorted({repr(float(v)) for v in np.ravel(space.high)})}


def signature_of(cls):
    return [[name, repr(p.default)] for name, p in inspect.signature(cls.__init__).parameters.items()
            if name != "self"]


class Types:
    """Collects the types of the returned values, ``{name: sorted list}``."""

    def __init__(self):
        self.seen = {}

    def add(self, name, value):
        if isinstance(value, dict):
            self.seen.setdefault(name + "/_keys", set()).add(json.dumps(list(value)))
            for key, sub in value.items():
                self.add(f"{name}/{key}", sub)
        else:
            self.seen.setdefault(name, set()).add(type_name(value))

    def result(self):
        return {name: sorted(v) for name, v in sorted(self.seen.items())}


def rows_to_store(n):
    """Give the observation numbers to store, for an episode of ``n`` decisions (0 is the reset)."""
    return sorted({k for k in range(min(n, FIRST_ROWS) + 1)} | {n})


def store(out, prefix, observations, infos, actions, rewards, terminated, truncated):
    rows = rows_to_store(len(actions))
    out[f"{prefix}/obs_rows"] = np.array(rows)
    picked = [observations[k] for k in rows]
    if isinstance(picked[0], dict):
        for key in picked[0]:
            out[f"{prefix}/obs/{key}"] = np.array([o[key] for o in picked], dtype=float)
    else:
        out[f"{prefix}/obs"] = np.array(picked, dtype=float)
    for key in infos[0]:
        out[f"{prefix}/info/{key}"] = np.array([i[key] for i in infos], dtype=float)
    out[f"{prefix}/actions"] = np.array(actions, dtype=float)
    out[f"{prefix}/rewards"] = np.array(rewards, dtype=float)
    out[f"{prefix}/terminated"] = np.array(terminated, dtype=bool)
    out[f"{prefix}/truncated"] = np.array(truncated, dtype=bool)


def store_start(out, prefix, bs, base):
    out[f"{prefix}/streams"] = np.array(stream_checksum())
    for name in START:
        out[f"{prefix}/{name}"] = np.array(getattr(bs.traf, name), dtype=float)
    if hasattr(base, "scenario"):
        out[f"{prefix}/scenario"] = np.array(json.dumps(dataclasses.asdict(base.scenario)))
        return
    for name, value in env_attributes(base)[0].items():
        if name.startswith(("env_wpt", "env_rwy", "env_target_alt", "env_poly", "env_obstacle")):
            out[f"{prefix}/{name}"] = value


def record_gym(bs, case, out):
    import bluesky_gym
    import gymnasium as gym
    bluesky_gym.register_envs()
    env_id, kwargs = CASES[case]
    spec, types, moved = gym.spec(env_id), Types(), 0
    cls = type(gym.make(env_id).unwrapped)

    def fly(prefix, env, reset, rng, max_decisions=None):
        nonlocal moved
        obs, info = env.reset(**reset)
        base = env.unwrapped
        store_start(out, prefix, bs, base)
        types.add("reset/obs", obs)
        types.add("reset/info", info)
        observations, infos, actions, rewards, term, trunc = [obs], [info], [], [], [], []
        while not (term and (term[-1] or trunc[-1])) and len(actions) != max_decisions:
            if rng is None:
                act = np.zeros(env.action_space.shape)
            elif case == "plan_waypoint":
                act = goal_action(bs, base, rng, env.action_space.shape)
            else:
                act = rng.uniform(-1.0, 1.0, env.action_space.shape)
            before = stream_checksum()
            obs, reward, ter, tru, info = env.step(act.copy())
            moved += before != stream_checksum()
            for name, value in (("obs", obs), ("reward", reward), ("terminated", ter), ("truncated", tru),
                                ("info", info)):
                types.add(f"step/{name}", value)
            for values, value in zip((observations, infos, actions, rewards, term, trunc),
                                     (obs, info, act, reward, bool(ter), bool(tru))):
                values.append(value)
        store(out, prefix, observations, infos, actions, rewards, term, trunc)

    ways = ("full",) if case == "competition" else ("full", "global")
    for way in ways:
        env = gym.make(env_id, **kwargs, **({} if way == "full" else {"max_episode_steps": 2}))
        for seed in SEEDS:
            bs.traf.reset()
            random.seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(40_000 + seed)
            for episode in range(EPISODES):
                reset = {"seed": seed} if way == "full" and episode == 0 else {}
                fly(f"{way}_{seed}/{episode}", env, reset, rng)
    if case in ("merge", "horizontal_cr"):
        for limit in LIMITS:
            bs.traf.reset()
            random.seed(3)
            np.random.seed(3)
            env = gym.make(env_id, max_episode_steps=limit)
            fly(f"limit_{limit}/0", env, {"seed": 3}, None, MAX_LIMIT_DECISIONS)
    return {
        "id": env_id, "class": cls.__name__, "entry_point": spec.entry_point,
        "max_episode_steps": spec.max_episode_steps, "signature": signature_of(cls),
        "observation_space": space_of(env.observation_space), "action_space": space_of(env.action_space),
        "types": types.result(), "rng_moved": moved, "made_spec_limit": gym.make(env_id).spec.max_episode_steps}


def record_zoo(bs, case, out):
    from bluesky_zoo import competition_v0, sector_cr_v0
    name, kwargs = CASES[case]
    cls = competition_v0.CompetitionZooEnv if name == "competition_v0" else sector_cr_v0.SectorCR
    env, types, moved = cls(**kwargs), Types(), 0
    names, scale = list(env.possible_agents), 1.0 if name == "competition_v0" else 0.1

    def row(values, size=None):
        """Give ``[agent, ...]``. NaN for an agent with no value."""
        shape = np.shape(next(iter(values.values())))
        return np.array([np.asarray(values[a], dtype=float) if a in values else np.full(shape, np.nan)
                         for a in names])

    def rows(values):
        first = next(iter(values.values()))
        return {k: row({a: v[k] for a, v in values.items()}) for k in first} if isinstance(first, dict) else row(values)

    def fly(prefix, reset, rng, max_decisions=None):
        nonlocal moved
        obs, info = env.reset(**reset)
        store_start(out, prefix, bs, env)
        types.add("reset/obs", obs[names[0]])
        types.add("reset/info", info[names[0]])
        observations, infos, actions, rewards, term, trunc = [rows(obs)], [rows(info)], [], [], [], []
        agents = [[a in env.agents for a in names]]
        while env.agents and len(actions) != max_decisions:
            act = scale * rng.uniform(-1.0, 1.0, (len(names), 2))
            before = stream_checksum()
            obs, reward, ter, tru, info = env.step({a: act[i].copy() for i, a in enumerate(names) if a in env.agents})
            moved += before != stream_checksum()
            a = next(iter(obs))
            for key, value in (("obs", obs), ("reward", reward), ("terminated", ter), ("truncated", tru),
                               ("info", info)):
                types.add(f"step/{key}", value[a])
            for values, value in zip((observations, infos, actions, rewards, term, trunc),
                                     (rows(obs), rows(info), act, row(reward), row(ter) == 1, row(tru) == 1)):
                values.append(value)
            agents.append([a in env.agents for a in names])
            if len(actions) > 1000:
                raise RuntimeError("the episode does not end")
        store(out, prefix, observations, infos, actions, rewards, term, trunc)
        out[f"{prefix}/agents"] = np.array(agents)

    for way in ("full",) if name == "competition_v0" else ("full", "global"):
        for seed in SEEDS:
            bs.traf.reset()
            random.seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(40_000 + seed)
            for episode in range(EPISODES):
                reset = {"seed": seed} if way == "full" and episode == 0 else {}
                fly(f"{way}_{seed}/{episode}", reset, rng, None if way == "full" else 2)
    a = names[0]
    return {
        "id": name, "class": cls.__name__, "signature": signature_of(cls), "possible_agents": names,
        "metadata_name": env.metadata["name"], "observation_space": space_of(env.observation_space(a)),
        "action_space": space_of(env.action_space(a)), "types": types.result(), "rng_moved": moved}


def work(case, args):
    bs = start_bluesky(args.ref)
    t0, out = time.perf_counter(), {}
    meta = (record_zoo if case.startswith("zoo_") else record_gym)(bs, case, out)
    meta.update(kwargs=CASES[case][1], seeds=SEEDS, episodes=EPISODES, versions=versions(args.ref))
    path = args.out / f"api_{case}.npz"
    np.savez_compressed(path, _meta=np.array(json.dumps(meta)), **out)
    n = {k.rsplit("/", 1)[0]: len(v) for k, v in out.items() if k.endswith("/rewards")}
    print(f"{path.name}: {path.stat().st_size} bytes, {sum(n.values())} decisions, rng_moved {meta['rng_moved']}, "
          f"{time.perf_counter() - t0:.0f} s; decisions {list(n.values())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", choices=tuple(CASES), default=tuple(CASES))
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--out", type=Path, default=REPO / "tests" / "golden")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--worker", metavar="CASE", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return work(args.worker, args)
    import subprocess

    def run(case):
        cmd = [sys.executable, __file__, "--worker", case, "--ref", str(args.ref), "--out", str(args.out)]
        p = subprocess.run(cmd, text=True, capture_output=True)
        text = [line for line in p.stdout.splitlines() if line.startswith("api_")]
        print("\n".join(text) if p.returncode == 0 and text else f"FAILED {case}\n{p.stdout[-800:]}\n{p.stderr[-3000:]}",
              flush=True)
        return p.returncode
    with ThreadPoolExecutor(args.workers) as pool:
        sys.exit(max(pool.map(run, args.cases)))


if __name__ == "__main__":
    main()
