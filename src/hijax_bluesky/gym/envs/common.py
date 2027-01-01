"""The base class of the single-agent environments of ``hijax_bluesky.gym.envs``."""

from ...extras.gymnasium_env import TaskEnv
from ...extras.precision import float64


class BlueSkyEnv(TaskEnv):
    """``TaskEnv`` in float64, whatever the JAX setting of the program is."""

    __init__ = float64(TaskEnv.__init__)
    reset = float64(TaskEnv.reset)
    step = float64(TaskEnv.step)
    render = float64(TaskEnv.render)
