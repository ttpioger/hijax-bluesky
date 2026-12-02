"""Cross-simulator test with the fly-straight policy (zero action).

Protocol of the competition test (``scripts/evaluate_competition.py`` of the
reference repo): one environment, ``reset(seed=42)`` for episode 0, then
``reset()`` with no seed, 1000 episodes. Here the environment is a wrapper on
the JAX simulator (``extras/gymnasium_env.py`` for SA, ``extras/zoo.py`` for MA
with 10 agents). The result is compared with the BlueSky result of the same
protocol, a file of the reference repo:

    bluesky_rl_transformer/results/competition_straight_<kind>_<episodes>_seed<seed>.json

That file has the mean and the standard deviation over the flights of the
eight score metrics (no value per flight). This script needs no BlueSky.

    uv run python scripts/cross_sim_straight.py --kind sa
    uv run python scripts/cross_sim_straight.py --kind ma

Output: ``results/cross_sim_straight_<kind>_seed<seed>.json`` (comparison and one row per flight).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]


def fly(kind, episodes, seed):
    """Give one row per flight: episode, aircraft and the eight metrics."""
    rows = []
    zero = np.zeros(2)
    if kind == "sa":
        from hijax_bluesky.extras.gymnasium_env import CompetitionEnv
        env = CompetitionEnv()
        for ep in range(episodes):
            env.reset(seed=seed if ep == 0 else None)
            ended = False
            while not ended:
                _, _, ter, tru, info = env.step(zero)
                ended = ter or tru
            rows.append({"episode": ep, "aircraft": env.agent, **{k: info[k] for k in METRIC_KEYS}})
    else:
        from hijax_bluesky.extras.zoo import CompetitionZooEnv
        env = CompetitionZooEnv(n_agents=10)
        for ep in range(episodes):
            env.reset(seed=seed if ep == 0 else None)
            while env.agents:
                _, _, ter, tru, infos = env.step({a: zero for a in env.agents})
                rows += [{"episode": ep, "aircraft": a, **{k: infos[a][k] for k in METRIC_KEYS}}
                         for a in infos if ter[a] or tru[a]]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["sa", "ma"])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref", type=Path, default=Path.home() / "PycharmProjects" / "bluesky-gym"
                    / "bluesky_rl_transformer" / "results")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)

    t0 = time.perf_counter()
    rows = fly(args.kind, args.episodes, args.seed)
    wall = time.perf_counter() - t0
    mean = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
    std = {k: float(np.std([r[k] for r in rows])) for k in METRIC_KEYS}

    ref_path = args.ref / f"competition_straight_{args.kind}_{args.episodes}_seed{args.seed}.json"
    out = {"kind": args.kind, "episodes": args.episodes, "seed": args.seed, "policy": "fly straight",
           "date": time.strftime("%Y-%m-%d %H:%M"), "jax": jax.__version__, "float": "float64",
           "n_flights": len(rows), "wall_seconds": wall, "mean": mean, "std": std}
    print(f"{args.kind}: {args.episodes} episodes of seed {args.seed}, {len(rows)} flights, {wall:.0f} s")
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        out["reference_file"] = str(ref_path)
        out["reference"] = {"n_flights": ref["n_flights"],
                            "mean": {k: ref["mean"][k] for k in METRIC_KEYS},
                            "std": {k: ref["std"][k] for k in METRIC_KEYS}}
        out["mean_difference"] = {k: mean[k] - ref["mean"][k] for k in METRIC_KEYS}
        out["std_difference"] = {k: std[k] - ref["std"][k] for k in METRIC_KEYS}
        print(f"flights: JAX {len(rows)}, BlueSky {ref['n_flights']}")
        print(f"{'metric':26s} {'JAX mean':>12s} {'BlueSky mean':>12s} {'difference':>11s} "
              f"{'JAX std':>12s} {'BlueSky std':>12s} {'difference':>11s}")
        for k in METRIC_KEYS:
            print(f"{k:26s} {mean[k]:12.4f} {ref['mean'][k]:12.4f} {out['mean_difference'][k]:11.2e} "
                  f"{std[k]:12.4f} {ref['std'][k]:12.4f} {out['std_difference'][k]:11.2e}")
    else:
        print(f"no reference file {ref_path}")
        for k in METRIC_KEYS:
            print(f"{k:26s} {mean[k]:12.4f} {std[k]:12.4f}")
    out["rows"] = rows
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"cross_sim_straight_{args.kind}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
