"""Gymnasium spaces of a task. Optional (extra ``wrappers``)."""

import numpy as np
from gymnasium import spaces


def observation_space(task):
    """Give the observation space of one agent: a ``Dict`` of ``Box``, float64."""
    return spaces.Dict({key: spaces.Box(low, high, shape=(size,), dtype=np.float64)
                        for key, (low, high, size) in task.obs_spec.items()})


def action_space(task):
    """Give the action space of one agent: a ``Box``, float64."""
    low, high, shape = task.action_spec
    return spaces.Box(low, high, shape=tuple(shape), dtype=np.float64)
