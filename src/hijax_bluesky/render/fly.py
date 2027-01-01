"""Record flights of an environment, and fly a recorded flight again. This module needs JAX and the wrappers."""

import functools
from dataclasses import fields

import jax
import numpy as np

from ..extras.batch_env import EnvPool
from ..extras.observations import ObsStatic
from ..frame import Frame
from ..tasks import competition, horizontal_cr, merge, plan_waypoint, sector_cr, static_obstacle, vertical
from ..types import ScenarioArrays
from .flight import Flight, save_flights

# ``Task.name`` -> task class, type of its scenario
TASKS = {"descent": (vertical.DescentTask, vertical.Scenario),
         "vertical_cr": (vertical.VerticalCRTask, vertical.Scenario),
         "plan_waypoint": (plan_waypoint.PlanWaypointTask, plan_waypoint.Scenario),
         "horizontal_cr": (horizontal_cr.HorizontalCRTask, horizontal_cr.Scenario),
         "static_obstacle": (static_obstacle.StaticObstacleTask, static_obstacle.Scenario),
         "sector_cr": (sector_cr.SectorCRTask, sector_cr.Scenario),
         "sector_cr_ma": (sector_cr.SectorCRZooTask, sector_cr.Scenario),
         "merge": (merge.MergeTask, merge.Scenario),
         "competition_sa": (competition.CompetitionTask, EnvPool),
         "competition_ma": (competition.CompetitionTask, EnvPool)}
PARTS = {"scenario": ScenarioArrays, "static": ObsStatic}        # the two fields of an ``EnvPool``


# ---------------------------------------------------------------------------
# the task and the scenario as plain values
# ---------------------------------------------------------------------------
def _plain(value):
    if hasattr(value, "_asdict"):
        return {k: _plain(v) for k, v in value._asdict().items()}
    return [_plain(v) for v in value] if isinstance(value, tuple) else value


def _like(default, value, what):
    """Give ``value`` with the type of ``default``, an argument of the task class."""
    if hasattr(default, "_asdict"):
        if not isinstance(value, dict) or set(value) != set(default._fields):
            raise ValueError(f"The argument {what!r} of the flight does not fit this version of hijax-bluesky.")
        return type(default)(**{k: _like(getattr(default, k), v, f"{what}.{k}") for k, v in value.items()})
    if isinstance(default, tuple):
        return tuple(_like(default[0], v, what) for v in value)
    return value if value is None or default is None else type(default)(value)


def task_arguments(task):
    """Give the arguments of a task as plain values, or None for a class that this package does not have."""
    if task.name not in TASKS or type(task) is not TASKS[task.name][0]:
        return None
    return {f.name: _plain(getattr(task, f.name)) for f in fields(task)}


def make_task(flight):
    """Give the task of a flight."""
    if flight.arguments is None:
        raise ValueError("This flight was recorded with a task class of a user. It can be drawn, but not flown again.")
    cls = TASKS[flight.task][0]
    defaults = {f.name: f.default for f in fields(cls)}
    if set(flight.arguments) != set(defaults):
        raise ValueError("The arguments of the flight do not fit this version of hijax-bluesky.")
    return cls(**{k: _like(defaults[k], v, k) for k, v in flight.arguments.items()})


def scenario_arrays(scenario):
    """Give ``{name: array}`` of a scenario. The names of the competition have two parts, as ``static.obstacle_lat``."""
    if isinstance(scenario, EnvPool):
        return {f"{part}.{name}": np.asarray(v) for part in PARTS
                for name, v in getattr(scenario, part)._asdict().items()}
    return {name: np.asarray(v) for name, v in scenario._asdict().items()}


def make_scenario(flight):
    """Give the scenario of a flight, for its task."""
    cls = TASKS[flight.task][1]
    names = ([f"{part}.{name}" for part in PARTS for name in PARTS[part]._fields] if cls is EnvPool else
             list(cls._fields))
    if set(flight.scenario) != set(names):
        raise ValueError("The scenario of the flight does not fit this version of hijax-bluesky.")
    if cls is EnvPool:
        return EnvPool(**{part: t(**{n: flight.scenario[f"{part}.{n}"] for n in t._fields}) for part, t in PARTS.items()})
    return cls(**flight.scenario)


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------
class FlightRecorder:
    """Keeps the flights of one environment. ``Camera`` calls ``start`` and ``decision``."""

    def __init__(self, task):
        self.task, self.seed, self.episode, self._flights, self._now = task, None, 0, [], None

    def start(self, state, scenario, map, frame, seed, info):
        self._finish()
        self.seed, self.episode = (self.seed, self.episode + 1) if seed is None else (int(seed), 0)
        self._now = {"map": map, "frames": [Frame(*(v[None] for v in frame))], "info": [info], "steps": [],
                     "scenario": scenario_arrays(scenario), "precision": str(frame.lat.dtype), "ended": None,
                     "seed": self.seed, "episode": self.episode}

    def decision(self, frames, action, **values):
        now = self._now
        if now is None or now["ended"]:            # recorded from the next reset on, until the end of the episode
            return
        now["frames"].append(frames)
        now["info"].append(values.pop("info"))
        now["steps"].append({"actions": np.array(action)[:len(self.task.agents)], "updates": len(frames.lat), **values})

    def end(self, result):
        """Note how the episode ended: "terminated" or "truncated"."""
        if self._now is not None and not self._now["ended"]:
            self._now["ended"] = result

    def _finish(self):
        if self._now is not None and self._now["steps"]:
            self._flights.append(self._flight())
        self._now = None

    def _flight(self):
        now, steps = self._now, self._now["steps"]
        frames = Frame(*(np.concatenate(v) for v in zip(*now["frames"])))
        real = np.flatnonzero(frames.alive[0])                            # the other rows are padding
        frames = Frame(*(v if name == "reached" else v[:, real] for name, v in frames._asdict().items()))
        return Flight(
            task=self.task.name, arguments=task_arguments(self.task), agents=list(self.task.agents), seed=now["seed"],
            episode=now["episode"], precision=now["precision"], dt=float(self.task.dt),
            action_frequency=int(self.task.action_frequency), map=now["map"], scenario=now["scenario"], frames=frames,
            **{k: np.array([s[k] for s in steps]) for k in ("actions", "updates", "reward", "terminated", "truncated")},
            info={k: np.array([row[k] for row in now["info"]]) for k in now["info"][0]}, result=now["ended"] or "not ended")

    @property
    def flights(self):
        """The recorded flights, the present one included."""
        return self._flights + ([self._flight()] if self._now is not None and self._now["steps"] else [])


def Recorder(env):
    """Give ``env`` with a recorder: a Gymnasium or a PettingZoo environment of this package.

    The result is used as ``env``. It has two more names: ``flights`` (a list of ``Flight``) and ``save(path)``. A
    recorder changes no value of a flight. It keeps all flights in memory. An episode is recorded from its
    ``reset`` to its end. Put it outside ``TimeLimit`` (``Recorder(gym.make(...))``) so that it sees the step limit.
    """
    from ..extras.camera import check_picture
    from ..extras.gymnasium_env import TaskEnv
    from ..extras.zoo import TaskParallelEnv
    base = getattr(env, "unwrapped", env)
    if not isinstance(base, (TaskEnv, TaskParallelEnv)):
        raise TypeError(f"{type(base).__name__} cannot be recorded. Recorder needs a single environment of "
                        "hijax_bluesky: no batch (make_vec) and no environment of another package.")
    check_picture(base.task)
    if base.camera.recorder is not None:
        raise ValueError("This environment has a recorder already.")
    recorder = base.camera.recorder = FlightRecorder(base.task)
    return _recording(env, recorder, isinstance(base, TaskParallelEnv))


def _recording(env, recorder, multi):
    import gymnasium as gym
    from pettingzoo.utils import BaseParallelWrapper

    class RecordedEnv(BaseParallelWrapper if multi else gym.Wrapper):
        def step(self, action):
            out = super().step(action)
            terminated, truncated = out[2], out[3]
            if multi:
                if not self.agents:
                    recorder.end("truncated" if any(truncated.values()) else "terminated")
            elif terminated or truncated:
                recorder.end("terminated" if terminated else "truncated")
            return out

        @property
        def flights(self):
            return recorder.flights

        def save(self, path):
            """Write the recorded flights to a flight file."""
            save_flights(path, recorder.flights)
    return RecordedEnv(env)


# ---------------------------------------------------------------------------
# fly again
# ---------------------------------------------------------------------------
def _in_precision(method, precision):
    @functools.wraps(method)
    def call(*args, **kwargs):
        with jax.enable_x64(precision == "float64"):
            return method(*args, **kwargs)
    return call


def flight_env(flight, render_mode=None):
    """Give an environment whose ``reset()`` always starts the scenario of ``flight``, in the precision of ``flight``."""
    from ..extras.gymnasium_env import TaskEnv
    from ..extras.zoo import TaskParallelEnv
    task, scenario = make_task(flight), make_scenario(flight)
    if list(task.agents) != flight.agents:
        raise ValueError("The agents of the flight do not fit its arguments.")
    base = TaskEnv if len(task.agents) == 1 else TaskParallelEnv

    class FlightEnv(base):
        def _new_scenario(self):
            return scenario

        def _map(self):
            return flight.map

    for name in ("__init__", "reset", "step", "render"):
        setattr(FlightEnv, name, _in_precision(getattr(FlightEnv, name), flight.precision))
    return FlightEnv(task, render_mode)


def fly_again(flight):
    """Fly a recorded flight again with its actions. Give the new ``Flight``. On the same computer it has the same bits."""
    env = Recorder(flight_env(flight))
    env.reset()
    for action in flight.actions:
        env.step(action[0] if len(flight.agents) == 1 else
                 {a: action[i] for i, a in enumerate(flight.agents) if a in env.agents})
    again = env.flights[0]
    again.seed, again.episode, again.result = flight.seed, flight.episode, flight.result
    return again
