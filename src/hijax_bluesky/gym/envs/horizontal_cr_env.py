"""``HorizontalCREnv-v0``: reach a waypoint between 5 intruders. The task is ``hijax_bluesky.tasks.horizontal_cr``."""

from ...tasks.horizontal_cr import HorizontalCRTask
from .common import BlueSkyEnv


class HorizontalCREnv(BlueSkyEnv):
    """``HorizontalCREnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(HorizontalCRTask(max_steps=None), render_mode)
