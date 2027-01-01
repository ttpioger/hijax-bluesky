"""``VerticalCREnv-v0``: descent with 5 intruders. The task is ``hijax_bluesky.tasks.vertical``."""

from ...tasks.vertical import VerticalCRTask
from .common import BlueSkyEnv


class VerticalCREnv(BlueSkyEnv):
    """``VerticalCREnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(VerticalCRTask(max_steps=None), render_mode)
