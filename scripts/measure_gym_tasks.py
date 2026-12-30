"""Measure the differences between the BlueSky Gym tasks and the recorded BlueSky episodes.

    uv run python scripts/measure_gym_tasks.py --name gym_tasks_laptop_cpu

For each file ``tests/golden/gym_*.npz`` the script replays the episode
(``tests/gym_replay.py``, ``tests/gym_cases.py``) and writes the largest
difference per value to ``results/<name>.json``:

- ``scenario``: the generator with the seed of the record against the recorded scenario;
- ``flight_eager``: the flight update by update, plain JAX (no ``jit``);
- ``flight_jit``: the same with ``jit``;
- ``steps_jit``: observation, reward, info, end flags and end state of each decision, ``jit``;
- ``steps_eager`` (with ``--eager-steps``): the same in plain JAX.

A difference of 0 means the same bits. One process per file (``--workers``), one thread each.
The file holds the JAX backend and the device. On a GPU use ``--workers 1`` (one process on the
GPU) and a limit for the plain JAX flight, which is slow there:

    python scripts/measure_gym_tasks.py --name gym_tasks_daic_gpu --workers 1 --eager-updates 300
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))


def work(job):
    name, eager_updates, eager_steps, golden = job
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")     # GPU: do not take all the memory
    import jax
    jax.config.update("jax_enable_x64", True)
    import gym_replay
    gym_replay.GOLDEN = Path(golden)
    import gym_cases
    t0 = time.perf_counter()
    out = gym_cases.measure(name, eager_updates=eager_updates, eager_steps=eager_steps)
    out["seconds"] = time.perf_counter() - t0
    out["backend"] = jax.default_backend()
    out["device"] = str(jax.devices()[0])
    return name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="results/<name>.json")
    ap.add_argument("--files", nargs="*", default=None, help="names without 'gym_' and '.npz' (default: fixed manifests)")
    ap.add_argument("--golden", type=Path, default=REPO / "tests" / "golden",
                    help="golden directory; use scratch/ for a pre-integration measurement")
    ap.add_argument("--merge", action="store_true", help="include the ten merge episodes in the default manifest")
    ap.add_argument("--vertical", action="store_true",
                    help="include the 24 episodes of descent and vertical_cr in the default manifest")
    ap.add_argument("--eager-updates", type=int, default=None,
                    help="updates of the plain JAX flight per file (default: all)")
    ap.add_argument("--eager-steps", action="store_true", help="also replay the decisions in plain JAX")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.files is None:
        import gym_cases
        names = list(gym_cases.FILES)
        if args.merge:
            names += list(gym_cases.MERGE_FILES)
        if args.vertical:
            names += list(gym_cases.VERTICAL_FILES)
    else:
        names = args.files
    golden = args.golden.resolve()
    jobs = [(n, args.eager_updates, args.eager_steps, str(golden)) for n in names]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        files = dict(pool.map(work, jobs))
    worst = {}
    for name, out in files.items():
        env = out["env"]
        for part, values in out.items():
            if isinstance(values, dict):
                slot = worst.setdefault(env, {}).setdefault(part, {})
                for key, value in values.items():
                    slot[key] = max(slot.get(key, 0), value)
    path = REPO / "results" / f"{args.name}.json"
    backend = sorted({f"{out['backend']} {out['device']}" for out in files.values()})
    path.write_text(json.dumps({"args": {k: str(v) if isinstance(v, Path) else v
                                         for k, v in vars(args).items()},
                                "backend": backend, "seconds": time.perf_counter() - t0,
                                "worst_per_env": worst, "files": files}, indent=1))
    print("backend:", ", ".join(backend))
    for env, parts in worst.items():
        print(env)
        for part, values in parts.items():
            shown = {k: (v if isinstance(v, int) else float(f"{v:.2g}")) for k, v in values.items() if v}
            print(f"  {part:13s} {shown}")
    print(f"{time.perf_counter() - t0:.0f} s, {path}")


if __name__ == "__main__":
    main()
