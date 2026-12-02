"""Draw scenarios of mode "competition" (top) and mode "paper" (bottom), same seeds.

Needs matplotlib, which is not a dependency of this repo. Run it with a Python
that has matplotlib, numpy and shapely, for example the reference repo's:

    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/plot_scenarios.py
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
# load the generator file directly: the package itself is not installed here
spec = importlib.util.spec_from_file_location(
    "scenario_gen", REPO / "src" / "hijax_bluesky" / "scenario_gen.py")
sg = importlib.util.module_from_spec(spec)
sys.modules["scenario_gen"] = sg
spec.loader.exec_module(sg)


def draw(ax, sc, title):
    nm = lambda ll: sg._latlon_to_nm(sc.center, ll)          # (north, east)
    xy = lambda pts: np.array([nm(p)[::-1] for p in pts])     # columns east, north
    sector = xy(sc.sector)
    ax.fill(*np.vstack([sector, sector[:1]]).T, fc="none", ec="tab:green", lw=1.5, label="sector")
    for i, o in enumerate(sc.obstacles):
        ax.fill(*xy(o.vertices).T, fc="0.55", ec="0.2", alpha=0.6,
                label="restricted area" if i == 0 else None)
    for i, r in enumerate(sc.intruder_routes):
        w = xy(r.waypoints)
        ax.plot(w[:, 0], w[:, 1], color="tab:red", lw=0.6, alpha=0.6,
                label="intruder route" if i == 0 else None)
        ax.plot(w[0, 0], w[0, 1], "o", color="tab:red", ms=3,
                label="intruder spawn" if i == 0 else None)
    for i, a in enumerate(sc.agents):
        s, g = xy([a.start])[0], xy([a.goal])[0]
        ax.plot([s[0], g[0]], [s[1], g[1]], color="tab:blue", lw=0.6, ls=":")
        ax.plot(*s, "^", color="tab:blue", ms=6, label="agent start" if i == 0 else None)
        ax.plot(*g, "*", color="tab:orange", ms=8, label="agent goal" if i == 0 else None)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("east [NM]")
    ax.set_ylabel("north [NM]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sa", "ma"], default="sa")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    kw = (dict(n_obstacles=5, n_intruders=10) if args.kind == "sa"
          else dict(n_obstacles=5, n_intruders=0, n_agents=10))
    fig, axes = plt.subplots(2, len(args.seeds), figsize=(4.2 * len(args.seeds), 9), squeeze=False)
    for j, seed in enumerate(args.seeds):
        for i, mode in enumerate(("competition", "paper")):
            sc = sg.make_generator(mode, **kw).generate(np.random.default_rng(seed))
            draw(axes[i, j], sc, f"mode {mode}, seed {seed}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    name = "single agent, 10 intruders" if args.kind == "sa" else "10 agents"
    fig.suptitle(f"Scenarios ({name}): mode competition (top) and mode paper (bottom). "
                 "The same seed gives different scenarios in the two modes.", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = args.out or REPO / "docs" / "figures" / f"scenarios_{args.kind}_competition_vs_paper.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
