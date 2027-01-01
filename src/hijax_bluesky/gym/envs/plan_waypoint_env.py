"""``PlanWaypointEnv-v0``: reach 5 waypoints. The task is ``hijax_bluesky.tasks.plan_waypoint``."""

from ...tasks.plan_waypoint import PlanWaypointTask
from .common import BlueSkyEnv


class PlanWaypointEnv(BlueSkyEnv):
    """``PlanWaypointEnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(PlanWaypointTask(max_steps=None), render_mode)
