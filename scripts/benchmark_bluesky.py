"""Speed of the BlueSky competition environments, as a baseline for ``benchmark.py``.

Needs BlueSky. Run with the Python of the reference repo:

    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/benchmark_bluesky.py --name laptop_cpu

Two measurements per environment, with uniform random actions:

- "env": ``env.step`` of the reference environment (commands, 10 simulated
  seconds, metrics, observation, reward). A reset is not in the time.
- "sim": ``bs.sim.step()`` only, with the traffic of a new episode (one
  simulated second, no metrics, no observation). 10 of these are one decision.

One process, one environment. Output: ``results/benchmark_bluesky_<name>.json``.
"""

import argparse
import contextlib
import io
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np


def bench_env(env, kind, decisions, seed):
    rng = np.random.default_rng(seed)
    spent, done_count, episodes = 0.0, 0, 0
    env.reset(seed=seed)
    while done_count < decisions:
        if kind == "sa":
            action = rng.uniform(-1, 1, 2)
            t0 = time.perf_counter()
            _, _, ter, tru, _ = env.step(action)
            spent += time.perf_counter() - t0
            ended = ter or tru
        else:
            actions = {a: rng.uniform(-1, 1, 2) for a in env.agents}
            t0 = time.perf_counter()
            env.step(actions)
            spent += time.perf_counter() - t0
            ended = not env.agents
        done_count += 1
        if ended:
            episodes += 1
            env.reset()
    return spent, episodes


def bench_sim(bs, env, seconds, seed):
    env.reset(seed=seed)
    n = int(bs.traf.ntraf)
    t0 = time.perf_counter()
    for _ in range(seconds):
        bs.sim.step()
    return time.perf_counter() - t0, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", type=Path, default=Path.home() / "PycharmProjects" / "bluesky-gym")
    ap.add_argument("--kinds", nargs="+", default=["ma10", "ma20", "sa"],
                    choices=["ma10", "ma20", "sa"])
    ap.add_argument("--decisions", type=int, default=600)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    sys.path.insert(0, str(args.ref))
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    with contextlib.redirect_stdout(io.StringIO()):
        import bluesky as bs
        from bluesky_gym.envs.competition_env import CompetitionEnv
        from bluesky_zoo.competition.competition import CompetitionZooEnv

    rows = []
    print(f"{'kind':5s} {'what':4s} {'aircraft':>8s} {'decisions/s':>12s} {'aircraft s/s':>13s}")
    for kind in args.kinds:
        with contextlib.redirect_stdout(io.StringIO()):
            env = CompetitionEnv() if kind == "sa" else CompetitionZooEnv(n_agents=int(kind[2:]))
            n = 11 if kind == "sa" else int(kind[2:])
            env_runs = [bench_env(env, kind, args.decisions, args.seed + r)
                        for r in range(args.repeats)]
            sim_runs = [bench_sim(bs, env, args.decisions, args.seed + r)
                        for r in range(args.repeats)]
            env.close()
        best = min(t for t, _ in env_runs)
        rows.append({"kind": kind, "what": "env", "aircraft_at_reset": n, "decisions": args.decisions,
                     "seconds_best": best, "seconds_all": [t for t, _ in env_runs],
                     "episodes_ended": [e for _, e in env_runs],
                     "decisions_per_second": args.decisions / best})
        print(f"{kind:5s} env  {n:8d} {args.decisions / best:12.1f} {'':>13s}", flush=True)
        best = min(t for t, _ in sim_runs)
        assert all(m == n for _, m in sim_runs)
        rows.append({"kind": kind, "what": "sim", "aircraft_at_reset": n,
                     "sim_seconds": args.decisions, "seconds_best": best,
                     "seconds_all": [t for t, _ in sim_runs],
                     "decisions_per_second": args.decisions / best / 10,
                     "aircraft_seconds_per_second": args.decisions * n / best})
        print(f"{kind:5s} sim  {n:8d} {args.decisions / best / 10:12.1f} "
              f"{args.decisions * n / best:13.3g}", flush=True)

    info = {"name": args.name, "date": time.strftime("%Y-%m-%d %H:%M"),
            "bluesky": getattr(bs, "__version__", "?"), "numpy": np.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "note": "MA: aircraft leave during an episode, so a later decision has fewer aircraft. "
                    "'sim' runs with the traffic of a new episode."}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"benchmark_bluesky_{args.name}.json"
    path.write_text(json.dumps({"info": info, "rows": rows}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
