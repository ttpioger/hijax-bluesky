"""Measure the speed of BlueSky Gym and of hijax-bluesky on your computer.

    python demo_speed.py --bluesky-python PATH --port-python PATH [--envs DescentEnv-v0 MergeEnv-v0] [--seconds 5]

The two paths are the Python programs of two virtual environments: one with BlueSky Gym, one with hijax-bluesky (extras
``scenario`` and ``wrappers``). One environment for both is not possible, because they need different versions of NumPy.
This file needs only NumPy, and you can copy it to another folder. If BlueSky Gym is a folder and not an installed package, set
PYTHONPATH to that folder.

The script makes two measurements, each simulator in its own process, in alternating order, ``--repeats`` times:

1. One episode at a time, one thread: the same script with the same seeds and the same actions; only the import changes. The
   script also compares the flights. If they differ, it gives no factor.
2. The whole computer: BlueSky Gym in several processes (``SubprocVecEnv`` of Stable-Baselines3; the faster of half and all
   logical processors), and the port with ``gymnasium.make_vec`` (the faster of 64 and 1,024 episodes at once).

The two factors belong to different conditions. Do not combine them. A decision is one ``env.step``.

The result is a file with named fields only: date, processor, number of processors, memory, system, versions, commit, settings and
times. It holds no user name, computer name, path, address or error text. The script sends nothing. If you want to share your
result, open an issue at https://github.com/ttpioger/hijax-bluesky/issues and attach the file.

We tested it on Linux only. It should also work on macOS and Windows.
"""

import argparse
import contextlib
import getpass
import importlib
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np

ENVS = ("DescentEnv-v0", "PlanWaypointEnv-v0", "HorizontalCREnv-v0", "VerticalCREnv-v0", "SectorCREnv-v0",
        "StaticObstacleEnv-v0", "MergeEnv-v0", "CompetitionEnv-v0")
MODULES = {"bluesky": "bluesky_gym", "port": "hijax_bluesky.gym"}
NAMES = {"bluesky": "BlueSky Gym", "port": "hijax-bluesky"}
PACKAGES = ("bluesky-gym", "bluesky-simulator", "hijax-bluesky", "jax", "jaxlib", "numpy", "gymnasium", "stable-baselines3")
# An episode that the step limit cuts leaves its aircraft in BlueSky Gym, so the next episode there starts at another position.
KEEPS_OLD_AIRCRAFT = ("PlanWaypointEnv-v0", "DescentEnv-v0")
WARM_UP = 3                      # steps that are not in the speed: JAX compiles in them
SAME = 1e-6                      # largest difference of a return between equal flights
BATCHES = (64, 1024)
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
XLA_ONE_THREAD = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


# ---- in the process of one simulator ----
def load(simulator):
    """Import a simulator. This is the only line of the user script that differs."""
    module = importlib.import_module(MODULES[simulator])
    module.register_envs()
    return module


def single(simulator, env_id, seconds):
    """Measurement 1. Give the speed and the flights."""
    start = time.perf_counter()
    import gymnasium as gym
    load(simulator)
    env = gym.make(env_id)
    imported = time.perf_counter() - start
    first, spent, steps, resets, flights, begin = 0.0, 0.0, 0, [], [], time.perf_counter()
    while steps <= WARM_UP or spent < seconds and time.perf_counter() - begin < 4 * seconds + 60:
        seed = len(flights)
        random.seed(seed)
        np.random.seed(seed)
        rng, total, decisions, done = np.random.default_rng(seed), 0.0, 0, False
        t = time.perf_counter()
        env.reset(seed=seed)
        resets.append(time.perf_counter() - t)
        while not done:
            action = rng.uniform(-1, 1, env.action_space.shape)
            t = time.perf_counter()
            _, reward, terminated, truncated, _ = env.step(action)
            t = time.perf_counter() - t
            if steps < WARM_UP:
                first += t
            else:
                spent += t
            steps, decisions, total, done = steps + 1, decisions + 1, total + float(reward), bool(terminated or truncated)
        flights.append([decisions, bool(terminated), bool(truncated), total])
    return {"decisions_per_second": (steps - WARM_UP) / spent, "import_s": imported, "first_reset_and_3_steps_s": resets[0] + first,
            "reset_ms": 1e3 * statistics.median(resets[1:] or resets), "flights": flights}


def make_bluesky(env_id, seed):
    """Give the function that makes one BlueSky Gym environment in a new process, with its own random numbers."""
    def make():
        import gymnasium as gym
        with contextlib.redirect_stdout(sys.stderr):
            load("bluesky")
            env = gym.make(env_id)
        random.seed(seed)
        np.random.seed(seed)
        return env
    return make


def many(simulator, env_id, seconds, size):
    """Measurement 2. size: processes of BlueSky Gym, or episodes at once of the port. Resets are in the time."""
    start = time.perf_counter()
    if simulator == "bluesky":
        from stable_baselines3.common.vec_env import SubprocVecEnv
        env = SubprocVecEnv([make_bluesky(env_id, seed) for seed in range(size)])
        shape = env.action_space.shape
    else:
        import gymnasium as gym
        load(simulator)
        env = gym.make_vec(env_id, num_envs=size)
        shape = env.single_action_space.shape
    made = time.perf_counter() - start
    actions = np.random.default_rng(0).uniform(-1, 1, (64, size, *shape))
    t = time.perf_counter()
    env.reset()
    for k in range(WARM_UP):
        env.step(actions[k])
    first = time.perf_counter() - t
    calls, begin = 0, time.perf_counter()
    while (spent := time.perf_counter() - begin) < seconds:
        env.step(actions[calls % 64])
        calls += 1
    env.close()
    return {"decisions_per_second": calls * size / spent, "import_and_make_s": made, "first_reset_and_3_steps_s": first}


def about(simulator):
    """Give the versions, the commit of the port, and the devices of JAX."""
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            found[name] = metadata.version(name)
    out = {"versions": found, "commit": None, "gpu": None}
    folder = Path(importlib.import_module(MODULES[simulator].split(".")[0]).__file__).parent
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        git = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=30)
        out["commit"] = git.stdout.strip() if git.returncode == 0 else None
    if simulator == "port":
        import jax
        out["gpu"] = next((d.device_kind for d in jax.devices() if d.platform == "gpu"), None)
    return out


def child(task):
    """Do one task and write its result to a file: the simulators print to the screen."""
    warnings.filterwarnings("ignore")
    what, simulator, *args, path = task
    call = {"about": about, "single": single, "many": many}[what]
    result = call(simulator, *(json.loads(a) for a in args))
    Path(path).write_text(json.dumps(result))


# ---- in the process of the user ----
class Failed(RuntimeError):
    """A measurement gave an error."""


def run(python, what, simulator, *args, threads=1, gpu=False):
    """Do a task in a new process."""
    env = dict(os.environ)
    if threads == 1:
        env.update(ONE_THREAD, XLA_FLAGS=XLA_ONE_THREAD)
    elif simulator == "bluesky":
        env.update(ONE_THREAD)                                 # one thread in each of its processes
    if not gpu:
        env["JAX_PLATFORMS"] = "cpu"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "result.json"
        done = subprocess.run([python, str(Path(__file__).resolve()), "--child", what, simulator, *map(json.dumps, args), str(path)],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
        if done.returncode or not path.exists():
            raise Failed(done.stderr.strip()[-1500:])
        return json.loads(path.read_text())


def processor():
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def memory_gb():
    with contextlib.suppress(ValueError, OSError, AttributeError):
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30)
    if sys.platform == "win32":
        import ctypes
        fields = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_ulonglong) for i in range(7)]
        status = type("Status", (ctypes.Structure,), {"_fields_": fields})()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.v0 / 2**30)
    return None


def compare(env_id, bluesky, port):
    """Compare the flights of measurement 1, over the episodes that both did. Give ``same, compared, left out``."""
    left_out, compared, same = 0, 0, True
    for a, b in zip(bluesky, port):
        same &= a[:3] == b[:3] and abs(a[3] - b[3]) <= SAME
        compared += 1
        if not same:
            break
        if a[2] and env_id in KEEPS_OLD_AIRCRAFT:
            left_out = min(len(bluesky), len(port)) - compared
            break
    return bool(same and compared), compared, left_out


def summary(results):
    """Give the median speed of the repeats, all speeds, and the medians of the other times."""
    speeds = [r["decisions_per_second"] for r in results]
    return {"decisions_per_second": statistics.median(speeds), "all_repeats": speeds,
            "repeats_differ_by_more_than_10_percent": max(speeds) > 1.1 * min(speeds),
            **{k: statistics.median(r[k] for r in results) for k in results[0] if k.endswith(("_s", "_ms"))}}


def measure(env_id, pythons, seconds, repeats, processes, gpu):
    """Do both measurements of one environment."""
    order = lambda items, k: items if k % 2 == 0 else items[::-1]
    one, flights = {"bluesky": [], "port": []}, {}
    for k in range(repeats):
        for s in order(["bluesky", "port"], k):
            result = run(pythons[s], "single", s, env_id, seconds)
            flights[s] = result.pop("flights")
            one[s].append(result)
    same, compared, left_out = compare(env_id, flights["bluesky"], flights["port"])
    first = {s: summary(r) for s, r in one.items()}
    first.update(same_flights=same, flights_compared=compared, flights_left_out_after_the_step_limit=left_out,
                 factor=first["port"]["decisions_per_second"] / first["bluesky"]["decisions_per_second"] if same else None)
    rows = [("bluesky", n, False) for n in processes] + [("port", n, False) for n in BATCHES]
    rows += [("port", n, True) for n in BATCHES] if gpu else []
    found = {row: [] for row in rows}
    gpu_error = False
    for k in range(repeats):
        for row in order(rows, k):
            if row[2] and gpu_error:
                continue
            try:
                found[row].append(run(pythons[row[0]], "many", row[0], env_id, seconds, row[1], threads=None, gpu=row[2]))
            except Failed as error:
                if not row[2]:
                    raise
                gpu_error = True                               # the CPU results stay
                print(f"  {env_id} on the GPU failed:\n{error}", flush=True)
    found = {row: r for row, r in found.items() if r}
    second = {"rows": [{"simulator": s, "processes" if s == "bluesky" else "episodes_at_once": n, "device": "gpu" if g else "cpu",
                        **summary(r)} for (s, n, g), r in found.items()]}
    best = lambda s: max(r["decisions_per_second"] for r in second["rows"] if r["simulator"] == s and r["device"] == "cpu")
    second["gpu_error"] = gpu_error
    second["factor"] = best("port") / best("bluesky") if same else None
    return {"one_episode_at_a_time_one_thread": first, "whole_computer": second}


def personal():
    """Give the texts that must not be in the file."""
    found = {str(Path.home()), Path.home().name, socket.gethostname()}
    with contextlib.suppress(OSError, KeyError, ImportError):
        found.add(getpass.getuser())
    return {t.lower() for t in found if t}


def remove_personal(computer, words):
    """Replace each text of the computer's description that holds a personal word."""
    if isinstance(computer, dict):
        return {k: remove_personal(v, words) for k, v in computer.items()}
    if isinstance(computer, str) and any(w in computer.lower() for w in words):
        return "removed: it holds the name of the user or of the computer"
    return computer


def table(title, rows):
    print(f"\n{title}")
    width = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(r, width)))


def number(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def show(envs):
    mark = lambda r: " (!)" if r["repeats_differ_by_more_than_10_percent"] else ""
    rows = [("environment", "simulator", "decisions/s", "reset ms", "import s", "first reset + 3 steps s", "factor")]
    for env_id, v in envs.items():
        if "error" in v:
            continue
        one = v["one_episode_at_a_time_one_thread"]
        for s in ("bluesky", "port"):
            r = one[s]
            factor = "" if s == "bluesky" else f"{one['factor']:.0f} x" if one["factor"] else "not the same flights"
            rows.append((env_id, NAMES[s], number(r["decisions_per_second"]) + mark(r), f"{r['reset_ms']:.2f}", f"{r['import_s']:.1f}",
                         f"{r['first_reset_and_3_steps_s']:.1f}", factor))
    table("1. One episode at a time, one thread, same seeds and actions", rows)
    rows = [("environment", "simulator", "decisions/s", "start s", "first reset + 3 steps s", "factor of the fastest (CPU)")]
    for env_id, v in envs.items():
        if "error" in v:
            continue
        for i, r in enumerate(many := v["whole_computer"]["rows"]):
            size = f"{r['processes']} processes" if r["simulator"] == "bluesky" else f"{r['episodes_at_once']} episodes, {r['device']}"
            factor = v["whole_computer"]["factor"]
            last = "" if i < len(many) - 1 else f"{factor:.0f} x" if factor else "not the same flights"
            rows.append((env_id, f"{NAMES[r['simulator']]}, {size}", number(r["decisions_per_second"]) + mark(r),
                         f"{r['import_and_make_s']:.1f}", f"{r['first_reset_and_3_steps_s']:.1f}", last))
    table("2. The whole computer, resets included", rows)
    print("\n  In 2, the port draws its scenarios from a pool of 256 that it makes at the start ('start s').\n"
          "  BlueSky Gym makes a new scenario at each reset.\n"
          "  (!): the repeats differ by more than 10 %. Close other programs and measure again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bluesky-python", required=True)
    parser.add_argument("--port-python", required=True)
    parser.add_argument("--envs", nargs="+", default=list(ENVS), choices=ENVS, metavar="ID")
    parser.add_argument("--seconds", type=float, default=5.0, help="time of one measurement (default 5)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("."), help="folder of the result file")
    args = parser.parse_args()
    pythons = {"bluesky": args.bluesky_python, "port": args.port_python}
    known = {}
    for s, python in pythons.items():
        try:
            known[s] = run(python, "about", s, threads=None, gpu=True)
        except (OSError, Failed) as error:
            raise SystemExit(f"{python} cannot import {MODULES[s]}.\n{error}") from None
    logical = os.cpu_count() or 1
    processes = sorted({max(1, logical // 2), logical})
    gpu = known["port"]["gpu"]
    runs = args.repeats * (2 + len(processes) + len(BATCHES) * (2 if gpu else 1))
    print(f"{len(args.envs)} environments, about {len(args.envs) * runs * (args.seconds + 7) / 60:.0f} minutes. "
          "Close other programs. Use mains power on a laptop.", flush=True)
    computer = {"processor": processor(), "logical_processors": logical, "memory_gb": memory_gb(),
                "system": f"{platform.system()} {platform.release()}", "gpu": gpu,
                **{s: {k: v for k, v in known[s].items() if k != "gpu"} for s in known}}
    envs = {}
    for env_id in args.envs:
        try:
            envs[env_id] = measure(env_id, pythons, args.seconds, args.repeats, processes, gpu)
            print(f"  {env_id} done", flush=True)
        except Failed as error:
            envs[env_id] = {"error": True}                     # the text can hold a path: screen only
            print(f"  {env_id} failed:\n{error}", flush=True)
    show(envs)
    text = json.dumps({"format": 1, "date": time.strftime("%Y-%m-%d"), "computer": remove_personal(computer, personal()),
                       "settings": {"seconds": args.seconds, "repeats": args.repeats, "steps_left_out": WARM_UP},
                       "environments": envs}, indent=1)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"hijax_speed_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(text + "\n")
    print(f"\nResult file: {path}\nNothing was sent. To share it, attach the file to an issue: "
          "https://github.com/ttpioger/hijax-bluesky/issues")
    return int(any("error" in v for v in envs.values()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2:])
    else:
        sys.exit(main())
