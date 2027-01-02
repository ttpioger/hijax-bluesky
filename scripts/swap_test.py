"""Fly models without noise on fixed scenarios, in one simulator: the swap test, the pilot tests and the reference lines (step P8).

    python scripts/swap_test.py --env MergeEnv-v0 --simulator bluesky --policies none random runs/<run>/final.zip --name <name>

Scenario k is that of ``reset(seed=k)``, k from ``--first-seed``. Policies: ``none`` (action 0), ``random`` (uniform, from
``numpy.random.default_rng(k)``) or a model file. The simulator is a server in its own Python, as in the training. Run the script
with the Python of BlueSky Gym (SB3 2.8.0). ``--in-process`` has no server: the script imports the simulator itself, as a user
does (G4). Then run it with the Python of that simulator.

Output: ``results/<name>_flights.npz``. For each policy ``p``: ``<p>/return``, ``/decisions``, ``/end`` (terminated, truncated),
``/counters``, ``/others`` (the other numbers of ``info`` at the end) and ``/crc``: a 32-bit checksum of each decision (float32
observation and reward, end flags, counters), 0 after the end. The result does not depend on ``--workers``.
"""

import argparse
import importlib
import json
import multiprocessing
import time
import zlib
from pathlib import Path

import numpy as np

from env_client import ONE_THREAD, ROOT, RemoteEnv, Server, decision_bytes, processor, split_info
from env_server import MODULES, reset, versions

ALGORITHMS = {"DescentEnv-v0": "PPO", "MergeEnv-v0": "SAC"}
CHUNK = 25                       # flights in one job
STATE = {}                       # of one worker: the environment and the last model


def start(simulator, env_id, python, in_process, path):
    import torch
    torch.set_num_threads(1)
    if in_process:
        import gymnasium as gym
        importlib.import_module(MODULES[simulator]).register_envs()
        env = gym.make(env_id)
        STATE.update(env=env, reset=lambda seed: reset(env, seed), server=None)
    else:
        server = Server(simulator, env_id, python, path=path)
        env = RemoteEnv(server)
        STATE.update(env=env, reset=lambda seed: env.reset(seed=seed), server=server)
    STATE.update(env_id=env_id, model=(None, None))


def policy(name, seed):
    shape = STATE["env"].action_space.shape
    if name == "none":
        return lambda obs: np.zeros(shape, np.float32)
    if name == "random":
        rng = np.random.default_rng(seed)
        return lambda obs: rng.uniform(-1, 1, shape).astype(np.float32)
    if STATE["model"][0] != name:
        import stable_baselines3
        STATE["model"] = name, getattr(stable_baselines3, ALGORITHMS[STATE["env_id"]]).load(name, device="cpu")
    model = STATE["model"][1]
    return lambda obs: model.predict(obs, deterministic=True)[0]


def fly(name, seed):
    """Fly one scenario. Give ``return, decisions, end flags, counters, others, checksums``."""
    act, total, crc, done = policy(name, seed), 0.0, [], False
    obs, _ = STATE["reset"](seed)
    while not done:
        obs, reward, terminated, truncated, info = STATE["env"].step(act(obs))
        counters, others = split_info(STATE["env_id"], info)
        total, done = total + float(reward), bool(terminated or truncated)
        crc.append(zlib.crc32(decision_bytes(obs, reward, terminated, truncated, list(counters.values()))))
    return total, len(crc), (bool(terminated), bool(truncated)), list(counters.values()), list(others.values()), crc


def job(task):
    name, seeds = task
    return name, seeds[0], [fly(name, seed) for seed in seeds]


def fly_all(env_id, simulator, policies, seeds, workers=6, python=None, in_process=False, path=None):
    """Give ``{policy: {field: array}}``, one row per seed, in the order of ``seeds``."""
    seeds = list(seeds)
    jobs = [(name, seeds[i:i + CHUNK]) for name in policies for i in range(0, len(seeds), CHUNK)]
    settings = simulator, env_id, python, in_process, path
    if workers == 1:
        start(*settings)
        done = [job(task) for task in jobs]
        if STATE["server"] is not None:
            STATE["server"].close()
    else:
        with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs)), start, settings) as pool:
            done = pool.map(job, jobs, chunksize=1)
    out = {}
    for name in policies:
        flights = [f for n, _, part in done if n == name for f in part]
        length = max(f[1] for f in flights)
        out[name] = {"return": np.array([f[0] for f in flights]), "decisions": np.array([f[1] for f in flights]),
                     "end": np.array([f[2] for f in flights]), "counters": np.array([f[3] for f in flights], np.int64),
                     "others": np.array([f[4] for f in flights]),
                     "crc": np.array([f[5] + [0] * (length - f[1]) for f in flights], np.uint32)}
    return out


def save(path, flights, about):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, about=json.dumps(about),
                        **{f"{name}/{field}": value for name, part in flights.items() for field, value in part.items()})


def load(path):
    """Give ``flights, about`` of a file of ``save``."""
    flights = {}
    with np.load(path) as data:
        for key in data.files:
            if key != "about":
                name, field = key.rsplit("/", 1)
                flights.setdefault(name, {})[field] = data[key]
        return flights, json.loads(str(data["about"]))


def main():
    import os
    os.environ.update(ONE_THREAD)                              # before a worker imports NumPy or JAX
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=tuple(ALGORITHMS))
    parser.add_argument("--simulator", required=True, choices=tuple(MODULES))
    parser.add_argument("--policies", required=True, nargs="+")
    parser.add_argument("--name", required=True)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--flights", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--python")
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    path = args.out / "results" / f"{args.name}_flights.npz"
    if path.exists():
        raise SystemExit(f"{path} exists.")
    for name in args.policies:
        if name not in ("none", "random") and not Path(name).is_file():
            raise SystemExit(f"There is no model file {name}.")
    begin = time.perf_counter()
    flights = fly_all(args.env, args.simulator, args.policies, range(args.first_seed, args.first_seed + args.flights),
                      args.workers, args.python, args.in_process)
    flights = {Path(n).parent.name + "/" + Path(n).stem if n.endswith(".zip") else n: f for n, f in flights.items()}
    if len(flights) != len(args.policies):
        raise SystemExit("Two model files have the same folder name and file name.")
    save(path, flights, {"env": args.env, "simulator": args.simulator, "first_seed": args.first_seed, "flights": args.flights,
                         "in_process": args.in_process, "versions": versions(("stable-baselines3", "torch", "numpy", "gymnasium")),
                         "processor": processor()[0], "avx512": processor()[1], "seconds": time.perf_counter() - begin})
    for name, f in flights.items():
        r = f["return"]
        print(f"{args.env} {args.simulator} {name}: mean return {r.mean():.3f}, std over flights {r.std(ddof=1):.3f}, decisions "
              f"{f['decisions'].min()}..{f['decisions'].max()}, cut by the step limit {f['end'][:, 1].sum()}")
    print(f"{path}, {time.perf_counter() - begin:.0f} s")


if __name__ == "__main__":
    main()
