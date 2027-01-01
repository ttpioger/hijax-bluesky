"""The flight file: recorded flights in one ``.zip`` file. NumPy only, no JAX.

Format (version 1). Everything is JSON, so a browser opens it with no library, and a file of another
person cannot run code:

- ``index.json``: ``format``, ``format_version``, ``package_version`` and ``flights``, a list with one summary per
  flight: ``entry`` (the name of its entry), ``task``, ``arguments``, ``agents``, ``seed``, ``episode``, ``precision``,
  ``result``, ``total_reward`` (one value per agent), ``time`` (s), ``decisions``, ``events``, ``final_info`` and ``baseline``
  (the index of the flight that this one is a variation of, or null).
- ``flights/000000.json``, one entry per flight:

  - to draw: ``map`` (``Task.map``) and ``frames``, one moment per simulator update and one for the start.
    ``frames[name][i]`` holds aircraft ``i`` (``reached``: waypoint ``i``) as integer steps: the first value, then the
    change from moment to moment. Value = sum of the steps / ``STEPS[name]``. Only the aircraft of the
    scenario are in the file, no padding;
  - to fly again: ``scenario`` (each array with its type, shape and values in full precision) and ``actions``
    ``[decision][agent]``;
  - ``reward``, ``terminated``, ``truncated`` ``[decision][agent]``, ``info[key]`` ``[decision + 1][agent]`` (row 0: the
    reset). ``null`` is "no value", for example the reward of an agent that flies no more;
  - ``dt`` (s, one update), ``action_frequency`` (updates of a full decision) and ``updates`` (the flown updates of
    each decision: an episode can end inside a decision);
  - ``edits``: an empty list. The browser viewer will use it.

Words: ``seed`` is the seed of the last ``reset(seed=...)``, and ``episode`` counts the resets after it.
"""

import io
import json
import math
import os
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from ..frame import Frame
from . import draw, scene

FORMAT, FORMAT_VERSION = "hijax-bluesky flights", 1
INDEX = "index.json"
ENTRY = "flights/{:06d}.json"
ENTRY_NAME = re.compile(r"flights/[0-9]{6}\.json")
MAX_BYTES = 200_000_000          # largest uncompressed size of one entry
STEPS = {"lat": 1e6, "lon": 1e6, "hdg": 100, "tas": 100, "alt": 10,      # steps per deg, deg, deg, m/s, m
         "alive": 1, "intrusion": 1, "reached": 1}
FLAGS = ("alive", "intrusion", "reached")
DTYPES = ("<f8", "<f4", "<i4", "<i8", "|b1")


class FlightFileError(ValueError):
    """The file is not a flight file that this version can read."""


@dataclass(eq=False)
class Flight:
    """One recorded flight. D decisions, U updates, A agents, N aircraft."""

    task: str                    # ``Task.name``
    arguments: dict              # arguments of the task, None for a task class of a user
    agents: list                 # names of the agents
    seed: int                    # or None
    episode: int
    precision: str               # "float64" or "float32", the precision of the flight
    dt: float                    # s
    action_frequency: int
    map: dict
    scenario: dict               # {name: array}
    frames: Frame                # [U + 1, N]
    actions: np.ndarray          # [D, A, ...]
    updates: np.ndarray          # [D] int
    reward: np.ndarray           # [D, A]
    terminated: np.ndarray       # [D, A] bool
    truncated: np.ndarray        # [D, A] bool
    info: dict                   # {key: [D + 1, A]}
    result: str                  # "terminated", "truncated" or "not ended"
    baseline: int = None
    edits: list = field(default_factory=list)

    def __len__(self):
        """The number of pictures: one for the start and one per update."""
        return len(self.frames.lat)

    def frame(self, k):
        return Frame(*(v[k] for v in self.frames))

    def shapes(self, k):
        """Give the shapes of picture ``k`` (``scene.shapes``)."""
        return scene.shapes(self.task, self.frame(k), self.map, self.frames.alt[max(k - 1, 0)][0])

    def image(self, k):
        """Give picture ``k`` as a ``PIL.Image`` (extra ``render``)."""
        return draw.draw(scene.size(self.task), self.shapes(k))

    def events(self):
        """Give the events as ``[update, event, number of the aircraft or waypoint]``.

        "intrusion" and "intrusion_end": the colour of the aircraft in the picture changes. "reached": a
        waypoint. "left": an aircraft leaves the traffic.
        """
        f, out = self.frames, []
        for values, on, off in ((f.intrusion & f.alive, "intrusion", "intrusion_end"), (f.reached, "reached", None),
                                (~f.alive, "left", None)):
            change = np.diff(values.astype(int), axis=0, prepend=0)
            out += [[int(k), on, int(i)] for k, i in zip(*np.nonzero(change == 1))]
            out += [[int(k), off, int(i)] for k, i in zip(*np.nonzero(change == -1)) if off]
        return sorted(out, key=lambda e: e[0])

    def summary(self):
        """Give the values of the flight in ``index.json``, without ``entry``."""
        flown = np.nansum(self.reward, axis=0)
        return {"task": self.task, "arguments": self.arguments, "agents": self.agents, "seed": self.seed,
                "episode": self.episode, "precision": self.precision, "result": self.result,
                "total_reward": flown, "time": float(np.sum(self.updates)) * self.dt,
                "decisions": len(self.actions), "events": self.events(),
                "final_info": {k: v[-1] for k, v in self.info.items()}, "baseline": self.baseline}

    def to_json(self):
        frames = {name: np.diff(np.rint(np.asarray(v, float) * STEPS[name]).astype(np.int64), axis=0, prepend=0).T
                  for name, v in self.frames._asdict().items()}
        scenario = {name: {"dtype": v.dtype.str, "shape": list(v.shape), "values": v.ravel()}
                    for name, v in self.scenario.items()}
        return {"dt": self.dt, "action_frequency": self.action_frequency, "updates": self.updates, "map": self.map,
                "frames": frames, "scenario": scenario, "actions": self.actions, "reward": self.reward,
                "terminated": self.terminated, "truncated": self.truncated, "info": self.info, "edits": self.edits}


# ---------------------------------------------------------------------------
# write
# ---------------------------------------------------------------------------
def _plain(value):
    """Give ``value`` with JSON types only. NaN gives None, an infinite value a text."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def _dump(value):
    return json.dumps(_plain(value), allow_nan=False, separators=(",", ":")).encode()


def _package_version():
    try:
        return version("hijax-bluesky")
    except PackageNotFoundError:
        return "0.0.0"


def save_flights(path, flights):
    """Write a list of ``Flight`` to a flight file. A file with that name is replaced when the new one is complete."""
    flights = list(flights)
    if not flights:
        raise ValueError("There is no flight to save. Fly at least one decision.")
    for i, flight in enumerate(flights):
        if flight.baseline is not None and not 0 <= flight.baseline < len(flights):
            raise ValueError(f"Flight {i} has the baseline {flight.baseline}, but there are {len(flights)} flights.")
    index = {"format": FORMAT, "format_version": FORMAT_VERSION, "package_version": _package_version(),
             "flights": [{"entry": ENTRY.format(i), **f.summary()} for i, f in enumerate(flights)]}
    path = os.fspath(path)
    part = f"{path}.{os.getpid()}.part"
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as file:
            file.writestr(INDEX, _dump(index))
            for i, flight in enumerate(flights):
                file.writestr(ENTRY.format(i), _dump(flight.to_json()))
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


# ---------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------
def _numbers(value, ndim, what, dtype=float):
    """Give the array of a nested list with ``ndim`` levels. None is NaN."""
    try:
        out = np.array(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise FlightFileError(f"{what} is not a table of numbers.") from error
    if out.size == 0 and out.ndim < ndim:
        out = out.reshape(out.shape + (0,) * (ndim - out.ndim))
    if out.ndim != ndim:
        raise FlightFileError(f"{what} has {out.ndim} dimensions, not {ndim}.")
    if dtype is not float and not np.array_equal(out, out.astype(dtype)):
        raise FlightFileError(f"{what} has values of the wrong type.")
    return out.astype(dtype)


def _number(value, what, whole=False):
    """Give a finite number above 0."""
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or not 0 < value < math.inf:
        raise FlightFileError(f"{what} is {value!r}, not a {'whole ' if whole else ''}number above 0.")
    return value


def _no_constant(name):
    raise ValueError(f"{name} is not a JSON value")


def _array(data, what):
    """Give an array of the scenario, with the bits of the recorded one."""
    if data["dtype"] not in DTYPES:
        raise FlightFileError(f"{what} has the unknown type {data['dtype']!r}.")
    shape = tuple(int(n) for n in data["shape"])
    values = [float(v) if isinstance(v, str) else v for v in data["values"]]
    if min(shape, default=0) < 0 or len(values) != math.prod(shape):
        raise FlightFileError(f"{what} has {len(values)} values for the shape {shape}.")
    return np.array([math.nan if v is None else v for v in values], dtype=data["dtype"]).reshape(shape)


def _map(data):
    """Give the map with arrays. ``areas`` and ``routes`` are lists of arrays ``[points, 2]``."""
    out = {}
    for key, value in data.items():
        if key in ("areas", "routes"):
            out[key] = [_numbers(v, 2, f"map.{key}") for v in value]
        elif isinstance(value, list):
            out[key] = _numbers(value, 1 if key == "center" else 2, f"map.{key}")
        else:
            out[key] = float(value)
        if not all(np.isfinite(v).all() for v in (out[key] if isinstance(out[key], list) else [out[key]])):
            raise FlightFileError(f"map.{key} has a value that is not a finite number.")
    return out


def _flight(summary, data):
    if summary["task"] not in scene.PICTURES:
        raise FlightFileError(f"unknown task {summary['task']!r}.")
    updates = _numbers(data["updates"], 1, "updates", np.int64)
    if (updates < 0).any():
        raise FlightFileError("updates has a negative value.")
    moments, decisions, agents = int(updates.sum()) + 1, len(updates), len(summary["agents"])
    frames = {}
    for name in Frame._fields:
        steps = _numbers(data["frames"][name], 2, f"frames.{name}", np.int64)
        if steps.size and steps.shape[1] != moments:
            raise FlightFileError(f"frames.{name} has {steps.shape[1]} moments, not {moments}.")
        values = np.cumsum(steps, axis=1).T if steps.size else np.zeros((moments, 0), np.int64)
        frames[name] = values.astype(bool) if name in FLAGS else values / STEPS[name]
    if len({frames[name].shape for name in Frame._fields if name != "reached"}) != 1 or not frames["lat"].size:
        raise FlightFileError("the values of frames do not have the same number of aircraft.")
    actions = _numbers(data["actions"], np.ndim(data["actions"]), "actions")
    table = {name: _numbers(data[name], 2, name, dtype)
             for name, dtype in (("reward", float), ("terminated", bool), ("truncated", bool))}
    info = {key: _info(value, f"info.{key}") for key, value in data["info"].items()}
    wrong = [name for name, v in {"actions": actions, **table}.items() if v.shape[:2] != (decisions, agents)]
    wrong += [f"info.{key}" for key, v in info.items() if v.shape != (decisions + 1, agents)]
    if wrong:
        raise FlightFileError(f"{wrong[0]} does not fit {decisions} decisions and {agents} agents.")
    return Flight(
        task=summary["task"], arguments=summary["arguments"], agents=list(summary["agents"]), seed=summary["seed"],
        episode=summary["episode"], precision=summary["precision"],
        dt=float(_number(data["dt"], "dt")), action_frequency=_number(data["action_frequency"], "action_frequency", True), map=_map(data["map"]),
        scenario={name: _array(v, f"scenario.{name}") for name, v in data["scenario"].items()},
        frames=Frame(**frames), actions=actions, updates=updates, **table, info=info, result=summary["result"],
        baseline=summary["baseline"], edits=list(data["edits"]))


def _info(value, what):
    """Keep integers and flags as they are."""
    out = np.array(value)
    return out if out.ndim == 2 and out.dtype.kind in "bi" else _numbers(value, 2, what)


class FlightFile:
    """A flight file. ``index``: the content of ``index.json``. ``file[i]`` unpacks flight ``i`` only.

    The reader accepts only the entry names of the format and a limited size per entry, and it never writes
    an entry to the disk. The file is read into memory at the start, so there is nothing to close.
    """

    def __init__(self, path, max_bytes=MAX_BYTES):
        self.path, self.max_bytes = os.fspath(path), max_bytes
        try:
            with open(self.path, "rb") as file:
                self._zip = zipfile.ZipFile(io.BytesIO(file.read()))
            names = self._zip.namelist()
        except zipfile.BadZipFile as error:
            raise FlightFileError(f"{self.path} is not a flight file: {error}.") from error
        bad = [n for n in names if n != INDEX and not ENTRY_NAME.fullmatch(n)]
        if bad or INDEX not in names or len(set(names)) != len(names):
            reason = f"unknown entry {bad[0]!r}" if bad else "no index.json, or an entry that is there two times"
            raise FlightFileError(f"{self.path} is not a flight file: {reason}.")
        self.index = self._read(INDEX)
        if not isinstance(self.index, dict) or self.index.get("format") != FORMAT:
            raise FlightFileError(f"{self.path} is not a flight file: index.json does not name the format.")
        if self.index.get("format_version") != FORMAT_VERSION:
            raise FlightFileError(f"{self.path} has format version {self.index.get('format_version')!r}. "
                                  f"This version of hijax-bluesky reads version {FORMAT_VERSION}.")
        flights = self.index.get("flights")
        if not isinstance(flights, list) or not all(isinstance(f, dict) and f.get("entry") in names and
                                                    f["entry"] != INDEX for f in flights):
            raise FlightFileError(f"{self.path} is damaged: index.json and the entries do not agree.")
        for i, row in enumerate(flights):
            baseline = row.get("baseline")
            if baseline is not None and (type(baseline) is not int or not 0 <= baseline < len(flights)):
                raise FlightFileError(f"{self.path} is damaged: flight {i} has the baseline {baseline!r}, "
                                      f"but there are {len(flights)} flights.")

    def __len__(self):
        return len(self.index["flights"])

    def __getitem__(self, i):
        if not -len(self) <= i < len(self):
            raise IndexError(f"{self.path} has {len(self)} flights, no flight {i}.")
        summary = self.index["flights"][i]
        try:
            return _flight(summary, self._read(summary["entry"]))
        except FlightFileError as error:
            raise FlightFileError(f"{self.path}, flight {i}: {error}") from error
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
            raise FlightFileError(f"{self.path}, flight {i} is damaged: {type(error).__name__} {error}.") from error

    def _read(self, name):
        try:
            size = self._zip.getinfo(name).file_size
            if size <= self.max_bytes:
                with self._zip.open(name) as entry:
                    data = entry.read(self.max_bytes + 1)
                size = len(data)
            if size > self.max_bytes:
                raise FlightFileError(f"{self.path}: the entry {name} is larger than {self.max_bytes} bytes.")
            return json.loads(data, parse_constant=_no_constant)
        except FlightFileError:
            raise
        except (zipfile.BadZipFile, ValueError, RecursionError, EOFError, NotImplementedError, RuntimeError, OSError,
                zlib.error) as error:
            raise FlightFileError(f"{self.path}: the entry {name} is damaged ({type(error).__name__}: {error}).") from error
