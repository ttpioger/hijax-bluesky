"""Gymnasium spaces of a task. Optional (extra ``wrappers``)."""

import numpy as np
from gymnasium import spaces


class RenderModeError(ValueError, TypeError):
    """The environments have no rendering.

    It is a ``TypeError`` too: ``make_vec_env(env_id)`` of Stable-Baselines3 asks for
    ``render_mode="rgb_array"`` by itself, and tries again with no render mode after a ``TypeError``.
    """


def check_render_mode(render_mode):
    """Give an error for a render mode: the environments have no rendering."""
    if render_mode is not None:
        raise RenderModeError(f"render_mode is {render_mode!r}. This environment has no rendering: use render_mode=None.")


def observation_space(task):
    """Give the observation space of one agent: a ``Dict`` of ``Box``, float64.

    A task with ``flat_obs`` gives one ``Box``.
    """
    boxes = {key: spaces.Box(low, high, shape=(size,), dtype=np.float64)
             for key, (low, high, size) in task.obs_spec.items()}
    if task.flat_obs:
        (box,) = boxes.values()
        return box
    return spaces.Dict(boxes)


def agent_obs(task, obs, row):
    """Give the observation of the agent in ``row`` from NumPy arrays ``{key: [N, size]}``.

    A dict in the key order of the reference, or one array for a task with ``flat_obs``.
    """
    out = {name: np.array(obs[name][row], np.float64) for name in task.obs_spec}
    if task.flat_obs:
        (out,) = out.values()
    return out


def action_space(task):
    """Give the action space of one agent: a ``Box``, float64."""
    low, high, shape = task.action_spec
    return spaces.Box(low, high, shape=tuple(shape), dtype=np.float64)
