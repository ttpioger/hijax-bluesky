"""One environment in its own Python process. ``env_client.py`` starts it; do not start it by hand.

    python env_server.py bluesky|port ID FD

The same file serves BlueSky Gym and hijax-bluesky. Only the name of the imported module differs (``MODULES``). It talks through the
open socket ``FD``. A request is a tuple, and each answer is ``("ok", value)`` or ``("error", text)``:

- ``("reset", seed)``: seed None continues the random streams. With a seed, ``random`` and ``numpy.random`` get it first.
- ``("step", action)``
- ``("skip", seed)``: a reset and one update, to move the random streams to the next episode (a flight takes no
  random number, D60). One update is necessary: BlueSky does not copy two resets with no update (D19).
- ``None``: stop.

The server never resets by itself. It stops when the other side closes the socket.
"""

import hashlib
import importlib
import platform
import random
import subprocess
import sys
import traceback
from importlib import metadata
from multiprocessing.connection import Connection
from pathlib import Path

import gymnasium as gym
import numpy as np

MODULES = {"bluesky": "bluesky_gym", "port": "hijax_bluesky.gym"}
CODE = {"bluesky": ("bluesky_gym", "core"), "port": ("hijax_bluesky",)}      # packages in the code checksum
PACKAGES = ("bluesky-gym", "bluesky-simulator", "openap", "hijax-bluesky", "jax", "jaxlib", "numpy", "gymnasium")
# BlueSky Gym removes the aircraft of these environments only when an episode ends by its end rule (D6).
KEEPS_OLD_AIRCRAFT = ("DescentEnv-v0", "PlanWaypointEnv-v0")


def versions(packages):
    out = {"python": platform.python_version()}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def code_checksum(folders):
    """Give 16 characters of the SHA-256 of all ``.py`` files below the folders."""
    total = hashlib.sha256()
    for folder in map(Path, folders):
        for path in sorted(folder.rglob("*.py")):
            total.update(str(path.relative_to(folder.parent)).encode() + b"\0" + path.read_bytes() + b"\0")
    return total.hexdigest()[:16]


def git_commit(folder):
    """Give the short commit of a folder, with ``+changes`` if tracked files differ from it. None: no git."""
    run = lambda *a: subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, timeout=30)
    try:
        commit, state = run("rev-parse", "--short", "HEAD"), run("status", "--porcelain", "-uno", "--", ".")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return commit.stdout.strip() + ("+changes" if state.stdout.strip() else "") if commit.returncode == 0 else None


def box(space):
    return np.asarray(space.low), np.asarray(space.high), str(space.dtype)


def facts(simulator, env):
    folders = [Path(importlib.import_module(name).__file__).parent for name in CODE[simulator]]
    return {"observation": [(k, *box(s)) for k, s in env.observation_space.spaces.items()],
            "action": box(env.action_space), "versions": versions(PACKAGES), "commit": git_commit(folders[0]),
            "code": code_checksum(folders)}


def remove_aircraft():
    """Do what ``DescentEnv.step`` of BlueSky Gym does at the end of an episode."""
    import bluesky as bs
    for name in list(bs.traf.id):
        bs.traf.delete(bs.traf.id2idx(name))


def reset(env, seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    return env.reset(seed=seed)


def skip(env, simulator, env_id, seed):
    reset(env, seed)
    terminated = env.step(np.zeros(env.action_space.shape))[2]
    if simulator == "bluesky" and env_id in KEEPS_OLD_AIRCRAFT and not terminated:
        remove_aircraft()


def main():
    simulator, env_id, connection = sys.argv[1], sys.argv[2], Connection(int(sys.argv[3]))
    try:
        importlib.import_module(MODULES[simulator]).register_envs()
        env = gym.make(env_id)
        calls = {"reset": lambda seed: reset(env, seed), "step": env.step,
                 "skip": lambda seed: skip(env, simulator, env_id, seed)}
        connection.send(("ok", facts(simulator, env)))
        while (request := connection.recv()) is not None:
            connection.send(("ok", calls[request[0]](request[1])))
    except (EOFError, ConnectionError):
        pass                                                   # the other side is gone
    except Exception:
        connection.send(("error", traceback.format_exc()))


if __name__ == "__main__":
    main()
