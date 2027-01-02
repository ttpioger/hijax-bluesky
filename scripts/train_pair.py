"""One training of the proof (step P8): Stable-Baselines3 here, the simulator in its own Python (``env_server.py``).

Run it with the Python of BlueSky Gym (SB3 2.8.0) for BOTH simulators (decision D75). Then only the simulator changes:

    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/train_pair.py --env DescentEnv-v0 --simulator port --seed 2000 --steps 2000000

Settings: those of ``main.py`` of BlueSky Gym (``MultiInputPolicy``, learning rate 3e-4, the rest as SB3). ``learn()`` does
the only reset at the start, with the seed. PPO collects whole blocks of 2,048 steps, so it can do some steps more than asked.

Output: ``runs/<name>/`` (``episodes.csv``, ``actions.f64``, ``step_<n>.zip`` each ``--save-every`` steps, ``final.zip``) and
``results/<name>_summary.json``. A training that broke is not overwritten: ``--again`` renames its folder to
``<name>.broken<n>``, and the summary gives the number of broken runs.
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from env_client import ROOT, Record, RemoteEnv, Server, processor, read_rows, write_json
from env_server import git_commit, versions

ALGORITHMS = {"DescentEnv-v0": "PPO", "MergeEnv-v0": "SAC"}
SB3_VERSION = "2.8.0"
LEARNING_RATE = 3e-4
WARM_UP = {"PPO": 3, "SAC": 200}          # steps left out of the speed: compiling, and the start of SAC with no update


def weights_checksum(model):
    """Give 32 characters of the SHA-256 of all weights of a model (also the entropy factor of SAC)."""
    total = hashlib.sha256()
    tensors = dict(model.policy.state_dict())
    if getattr(model, "log_ent_coef", None) is not None:
        tensors["log_ent_coef"] = model.log_ent_coef
    for name in sorted(tensors):
        total.update(name.encode() + b"\0" + tensors[name].detach().cpu().numpy().tobytes())
    return total.hexdigest()[:32]


def new_folder(folder, again):
    """Make the folder of a run. Give the number of broken runs before it."""
    broken = len(list(folder.parent.glob(folder.name + ".broken*")))
    if folder.exists():
        if not again:
            raise SystemExit(f"{folder} exists. Use --again if that run broke (its folder is renamed, not removed).")
        broken += 1
        folder.rename(folder.with_name(f"{folder.name}.broken{broken}"))
    folder.mkdir(parents=True)
    return broken


def train(args):
    import stable_baselines3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    if stable_baselines3.__version__ != SB3_VERSION and not args.any_sb3:
        raise SystemExit(f"This Python has Stable-Baselines3 {stable_baselines3.__version__}. The proof uses {SB3_VERSION}, "
                         "the version of BlueSky Gym, for both simulators (D75). Use the Python of BlueSky Gym.")
    torch.set_num_threads(1)
    algorithm = args.algorithm or ALGORITHMS[args.env]
    name = args.name or f"p8_{args.env.split('Env')[0].lower()}_{args.simulator}_seed{args.seed}"
    summary_file = args.out / "results" / f"{name}_summary.json"
    if summary_file.exists() and not args.again:
        raise SystemExit(f"{summary_file} exists. This run is complete.")
    folder = args.out / "runs" / name
    begin = time.perf_counter()
    with Server(args.simulator, args.env, args.python, args.timeout, args.path) as server:
        broken = new_folder(folder, args.again)
        record = Record(folder, args.env)
        env = RemoteEnv(server, record)
        model = getattr(stable_baselines3, algorithm)("MultiInputPolicy", env, learning_rate=LEARNING_RATE, seed=args.seed,
                                                      device="cpu")
        first_weights, warm_up, marks = weights_checksum(model), WARM_UP[algorithm], {}

        class Save(BaseCallback):
            def _on_step(self):
                if self.num_timesteps == warm_up:
                    marks["warm"] = time.perf_counter(), env.seconds
                if self.num_timesteps % args.save_every == 0:
                    model.save(folder / f"step_{self.num_timesteps:08d}")
                return True

        setup = time.perf_counter() - begin
        model.learn(total_timesteps=args.steps, callback=Save())
        end, env_end = time.perf_counter(), env.seconds
        record.close()
        model.save(folder / "final")
    steps, (warm, env_warm) = model.num_timesteps, marks["warm"]
    per_step = (end - warm) / (steps - warm_up)
    returns = [float(row["return"]) for row in read_rows(folder)]
    cpu, avx512 = processor()
    summary = {
        "run": name, "env": args.env, "simulator": args.simulator, "algorithm": algorithm, "seed": args.seed,
        "settings": f"MultiInputPolicy, learning rate {LEARNING_RATE}, other settings as Stable-Baselines3",
        "steps_asked": args.steps, "steps_done": steps, "episodes_finished": len(returns), "broken_runs_before": broken,
        "parameters": sum(p.numel() for p in model.policy.parameters()),
        "parameters_trained": sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
        "mean_return_last_100": float(np.mean(returns[-100:])) if returns else None,
        "weights_start": first_weights, "weights_end": weights_checksum(model),
        "episodes_checksum": hashlib.sha256((folder / "episodes.csv").read_bytes()).hexdigest()[:32],
        "seconds": {"start": setup, "learn": end - begin - setup, "per_step": per_step,
                    "per_step_env": (env_end - env_warm) / (steps - warm_up)},
        "hours_for_1000000_steps": per_step * 1e6 / 3600,
        "learner": versions(("stable-baselines3", "torch", "numpy", "gymnasium")),
        "server": {k: server.facts[k] for k in ("versions", "commit", "code")}, "scripts_commit": git_commit(ROOT),
        "threads": 1, "processor": cpu, "avx512": avx512, "finished": time.strftime("%Y-%m-%d %H:%M"),
    }
    write_json(summary_file, summary)
    print(f"{name}: {steps} steps, {len(returns)} episodes, {1e3*per_step:.2f} ms per step "
          f"({1e3*summary['seconds']['per_step_env']:.2f} ms in the environment), "
          f"{summary['hours_for_1000000_steps']:.2f} h for 1,000,000 steps. {summary_file}")
    return summary


def parse(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True)
    parser.add_argument("--simulator", required=True, choices=("bluesky", "port"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--algorithm", choices=tuple(WARM_UP), help="default: PPO for descent, SAC for merge")
    parser.add_argument("--name", help="name of the run (default: p8_<env>_<simulator>_seed<seed>)")
    parser.add_argument("--out", type=Path, default=ROOT, help="folder of runs/ and results/ (default: the repo)")
    parser.add_argument("--save-every", type=int, default=100_000)
    parser.add_argument("--python", help="Python of the simulator (default: $BLUESKY_PYTHON or $PORT_PYTHON)")
    parser.add_argument("--path", help="a folder before all others on the module path of the server (controls only)")
    parser.add_argument("--timeout", type=float, default=300.0, help="longest wait for one answer of the server, s")
    parser.add_argument("--again", action="store_true", help="the earlier run with this name broke: rename it, start again")
    parser.add_argument("--any-sb3", action="store_true", help="accept another version of Stable-Baselines3 (tests only)")
    args = parser.parse_args(args)
    if args.env not in ALGORITHMS and args.algorithm is None:
        parser.error(f"--algorithm is necessary for {args.env}")
    if args.steps <= 200:
        parser.error("--steps must be more than 200")
    return args


if __name__ == "__main__":
    sys.exit(train(parse()) is None)
