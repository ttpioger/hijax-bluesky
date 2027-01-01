"""``StaticObstacleEnv-v0``: reach a waypoint between restricted areas. The task is ``hijax_bluesky.tasks.static_obstacle``."""

from ...tasks.static_obstacle import StaticObstacleTask
from .common import BlueSkyEnv


class StaticObstacleEnv(BlueSkyEnv):
    """``StaticObstacleEnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(StaticObstacleTask(max_steps=None), render_mode)
