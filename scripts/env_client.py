"""The learner's side of ``env_server.py``: an environment of another Python as a ``gymnasium.Env``, and the record of its episodes.

Needs only Gymnasium and NumPy. It runs in the venv of BlueSky Gym and in that of the port. Linux and macOS only
(the server gets its socket as an open file).

A server that stops, that gives an error or that does not answer in time is a ``ServerError``, never a wait without end.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pipe
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]
PYTHONS = {"bluesky": os.environ.get("BLUESKY_PYTHON", str(HOME / "PycharmProjects/bluesky-gym/.venv/bin/python")),
           "port": os.environ.get("PORT_PYTHON", str(ROOT / ".venv/bin/python"))}
# One thread for each process. Compiling can still use more.
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
COUNTERS = {"MergeEnv-v0": ("faf_reach", "total_intrusions")}     # whole numbers in ``info``; equal in both simulators


class ServerError(RuntimeError):
    """The environment server stopped, gave an error or did not answer."""


class Server:
    """A running ``env_server.py``. path: a folder before all others on the module path of the server (for the controls)."""

    def __init__(self, simulator, env_id, python=None, timeout=300.0, path=None):
        python = str(python or PYTHONS[simulator])
        if shutil.which(python) is None:
            raise ServerError(f"There is no Python program at {python!r} (simulator {simulator!r}).")
        self.name, self.timeout = f"{simulator} {env_id}", timeout
        self.stderr = tempfile.TemporaryFile("w+")
        env = {**os.environ, **ONE_THREAD}
        if path is not None:
            env["PYTHONPATH"] = str(path)
        self.connection, other = Pipe()
        with other:
            self.process = subprocess.Popen(
                [python, str(Path(__file__).with_name("env_server.py")), simulator, env_id, str(other.fileno())],
                pass_fds=[other.fileno()], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.stderr)
        try:
            self.facts = self.answer()
        except ServerError:
            self.close()
            raise

    def answer(self):
        try:
            if not self.connection.poll(self.timeout):
                self.process.kill()
                raise ServerError(f"The server ({self.name}) gave no answer in {self.timeout:g} s. It is stopped now.")
            kind, value = self.connection.recv()
        except (EOFError, ConnectionError):
            try:
                code = self.process.wait(10)
            except subprocess.TimeoutExpired:
                code = "none, it still runs"
            self.stderr.seek(0)
            last = "".join(self.stderr.readlines()[-15:])
            raise ServerError(f"The server ({self.name}) stopped. Exit code: {code}. Its last messages:\n{last}") from None
        if kind == "error":
            raise ServerError(f"Error in the server ({self.name}):\n{value}")
        return value

    def call(self, name, value=None):
        try:
            self.connection.send((name, value))
        except (BrokenPipeError, ConnectionError):
            pass                                               # ``answer`` gives the reason
        return self.answer()

    def close(self):
        if self.process.poll() is None:
            try:
                self.connection.send(None)
                self.process.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.connection.close()
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


def float32_bytes(obs):
    """Give the observation as the network gets it: float32, keys in alphabetical order."""
    return b"".join(np.asarray(obs[k], np.float32).tobytes() for k in sorted(obs))


def decision_bytes(obs, reward, terminated, truncated, counters):
    """Give what must be equal in both simulators after one decision."""
    return (float32_bytes(obs) + np.float32(reward).tobytes() + bytes([bool(terminated), bool(truncated)])
            + np.array(counters, np.int64).tobytes())


def split_info(env_id, info):
    """Give the whole-number counters and the other numbers of ``info``, each in alphabetical order."""
    names = COUNTERS.get(env_id, ())
    counters = {k: int(info[k]) for k in sorted(names)}
    if any(counters[k] != info[k] for k in counters):
        raise ValueError(f"A counter is not a whole number: {info}")
    return counters, {k: float(info[k]) for k in sorted(info) if k not in names and np.ndim(info[k]) == 0}


class EpisodeSum:
    """The checksum and the sums of one episode."""

    def __init__(self, env_id, obs):
        self.env_id, self.hash, self.decisions, self.total = env_id, hashlib.sha256(float32_bytes(obs)), 0, 0.0
        self.end, self.counters, self.others, self.inverse = (False, False), {}, {}, 0.0

    def step(self, action, obs, reward, terminated, truncated, info):
        self.counters, self.others = split_info(self.env_id, info)
        self.hash.update(np.asarray(action, np.float64).tobytes())
        self.hash.update(decision_bytes(obs, reward, terminated, truncated, list(self.counters.values())))
        if self.env_id == "MergeEnv-v0":                       # the weight of the drift sums in ``check_pair.py``, 1/m
            self.inverse += 1.0 / (float(obs["waypoint_distance"][0]) * 250 * 1852.0)
        self.decisions, self.total, self.end = self.decisions + 1, self.total + float(reward), (bool(terminated), bool(truncated))

    def row(self):
        return {"decisions": self.decisions, "return": repr(self.total), "terminated": int(self.end[0]),
                "truncated": int(self.end[1]), **self.counters, **{k: repr(v) for k, v in self.others.items()},
                "inverse_distance": repr(self.inverse),
                "checksum": self.hash.hexdigest()[:32]}


class Record:
    """The files of a training: ``episodes.csv`` (a row per finished episode) and ``actions.f64`` (all actions, float64).

    The actions are in float64: the first 100 actions of SAC are random float64 numbers, and float32 would change them.
    """

    def __init__(self, folder, env_id):
        self.env_id, self.folder = env_id, Path(folder)
        self.rows, self.writer, self.episode, self.first = open(self.folder / "episodes.csv", "w", newline=""), None, None, 0
        self.actions, self.count = open(self.folder / "actions.f64", "wb"), 0

    def reset(self, obs):
        self.episode = EpisodeSum(self.env_id, obs)

    def step(self, action, obs, reward, terminated, truncated, info):
        self.actions.write(np.asarray(action, np.float64).tobytes())
        self.episode.step(action, obs, reward, terminated, truncated, info)
        if terminated or truncated:
            row = {"episode": self.count, "first_decision": self.first, **self.episode.row()}
            if self.writer is None:
                self.writer = csv.DictWriter(self.rows, list(row))
                self.writer.writeheader()
            self.writer.writerow(row)
            self.rows.flush()                                  # a job that is killed keeps its finished episodes
            self.actions.flush()
            self.first, self.count = self.first + self.episode.decisions, self.count + 1

    def close(self):
        self.rows.close()
        self.actions.close()


class RemoteEnv(gym.Env):
    """The environment of a ``Server`` for a learner. ``seconds``: the time in the server and the pipe."""

    metadata = {"render_modes": []}

    def __init__(self, server, record=None):
        make = lambda low, high, dtype: spaces.Box(low, high, dtype=np.dtype(dtype))
        self.observation_space = spaces.Dict({k: make(*b) for k, *b in server.facts["observation"]})
        self.action_space = make(*server.facts["action"])
        self.server, self.record, self.seconds = server, record, 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        start = time.perf_counter()
        obs, info = self.server.call("reset", seed)
        self.seconds += time.perf_counter() - start
        if self.record is not None:
            self.record.reset(obs)
        return obs, info

    def step(self, action):
        start = time.perf_counter()
        obs, reward, terminated, truncated, info = self.server.call("step", action)
        self.seconds += time.perf_counter() - start
        out = obs, float(reward), bool(terminated), bool(truncated), info
        if self.record is not None:
            self.record.step(action, *out)
        return out


def read_rows(folder):
    with open(Path(folder) / "episodes.csv", newline="") as file:
        return list(csv.DictReader(file))


def read_actions(folder, size):
    return np.fromfile(Path(folder) / "actions.f64", np.float64).reshape(-1, size)


def processor():
    """Give the name of the processor, and if it has AVX-512 (None: not known)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None, None
    name = next((line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("model name")), None)
    return name, "avx512f" in text


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")                # a full disk or a killed job leaves no half file with the final name
    part.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(part, path)
