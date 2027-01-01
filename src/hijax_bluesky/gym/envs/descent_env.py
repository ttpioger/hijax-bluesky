"""``DescentEnv-v0``: hold the target altitude, then land. The task is ``hijax_bluesky.tasks.vertical``."""

from ...tasks.vertical import DescentTask
from .common import BlueSkyEnv


class DescentEnv(BlueSkyEnv):
    """``DescentEnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(DescentTask(max_steps=None), render_mode)
