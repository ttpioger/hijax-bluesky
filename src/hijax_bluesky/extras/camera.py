"""The pictures of one environment: ``render_mode`` and recording. Optional (extras ``render`` and ``window``).

The wrappers ``TaskEnv`` and ``TaskParallelEnv`` give each reset and each decision to a ``Camera``. The
camera only reads. The state, the observation and the reward always come from ``Task.step``, so a flight has the
same bits with each render mode and with a recorder. For the pictures inside a decision the camera calls a
second compiled function (``Task.trace``). JAX compiles it only when somebody looks or records.

Render modes, as BlueSky Gym:

- ``"human"``: a window shows one picture at ``reset`` and one per simulator update in ``step``.
- ``"rgb_array"``: ``render()`` gives a picture of the present state, ``[height, width, 3]``, uint8.
"""

import numpy as np

from ..frame import Frame
from ..render import draw, need, scene, window
from ..tasks.base import compiled_pictures

RENDER_MODES = ("rgb_array", "human")


def check_render_mode(task, render_mode):
    """Give an error for a render mode that the task or this computer cannot do.

    For "rgb_array" a missing picture or package is an error at the first ``render()``, not here:
    ``make_vec_env(id)`` of Stable-Baselines3 asks for that mode by itself, for each training.
    """
    if render_mode is None:
        return
    if render_mode not in RENDER_MODES:
        raise ValueError(f"render_mode is {render_mode!r}. It must be None, 'rgb_array' or 'human'.")
    if render_mode == "human":
        check_picture(task)
        need("PIL")
        window.load_pygame()


def check_picture(task):
    if task.name is None:
        raise ValueError(f"{type(task).__name__} has no picture (Task.name is None).")


def to_numpy(frame):
    return Frame(*(np.asarray(v) for v in frame))


class Camera:
    """The pictures of one environment. recorder: an object with ``start`` and ``decision`` (``render.fly``), or None."""

    def __init__(self, task, render_mode):
        check_render_mode(task, render_mode)
        self.task, self.mode, self.recorder, self.window = task, render_mode, None, None
        self._scenario = self._make_map = self._map = None
        if render_mode == "human":
            self.window = window.Window(scene.size(task.name), f"hijax-bluesky: {task.name}")

    @property
    def active(self):
        """True: the camera needs the updates inside each decision."""
        return self.mode == "human" or self.recorder is not None

    @property
    def map(self):
        """``Task.map`` of the episode, made at the first use."""
        if self._map is None:
            self._map = self._make_map()
        return self._map

    def reset(self, state, scenario, make_map, seed, info):
        """Start an episode. make_map: gives ``Task.map``. info: ``{key: value of each agent}``."""
        self._scenario, self._make_map, self._map = scenario, make_map, None
        if not self.active:
            return
        frame = self._frame(state)
        self._altitude = frame.alt[0]
        if self.recorder is not None:
            self.recorder.start(state, scenario, self.map, frame, seed, info)
        self._show(frame)

    def step(self, before, action, after, **values):
        """Show and record a decision. before, after: the states. values: what the recorder keeps of it."""
        frames, flown = compiled_pictures(self.task)[1](before, self._scenario, action)
        n = int(np.sum(np.asarray(flown)))
        frames = Frame(*(np.array(v)[:n] for v in frames))
        if n:                                                # the last update is the state of the flight itself
            last = self._frame(after)
            for name in ("lat", "lon", "hdg", "tas", "alt", "intrusion"):
                getattr(frames, name)[-1] = getattr(last, name)
        if self.recorder is not None:
            self.recorder.decision(frames, action, **values)
        for k in range(n):
            self._show(Frame(*(v[k] for v in frames)))

    def render(self, state):
        """Give the picture of the present state in mode "rgb_array", else None."""
        if self.mode != "rgb_array":
            return None
        if state is None:
            raise RuntimeError("Call reset() before render().")
        check_picture(self.task)
        return draw.picture(self.task.name, self._frame(state), self.map)

    def close(self):
        if self.window is not None:
            self.window.close()

    def _frame(self, state):
        return to_numpy(compiled_pictures(self.task)[0](state, self._scenario))

    def _show(self, frame):
        if self.window is not None:
            self.window.show(draw.picture(self.task.name, frame, self.map, self._altitude))
            self._altitude = frame.alt[0]
