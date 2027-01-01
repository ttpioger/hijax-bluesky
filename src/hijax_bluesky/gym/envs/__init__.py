"""The environment classes, with the names, modules and arguments of ``bluesky_gym.envs``.

A class that is made directly has no step limit, as in BlueSky Gym: the limit belongs to the
registration (``gymnasium.make`` adds the wrapper ``TimeLimit``).
"""

from .competition_env import CompetitionEnv
from .descent_env import DescentEnv
from .horizontal_cr_env import HorizontalCREnv
from .merge_env import MergeEnv
from .plan_waypoint_env import PlanWaypointEnv
from .sector_cr_env import SectorCREnv
from .static_obstacle_env import StaticObstacleEnv
from .vertical_cr_env import VerticalCREnv

__all__ = ["CompetitionEnv", "DescentEnv", "HorizontalCREnv", "MergeEnv", "PlanWaypointEnv",
           "SectorCREnv", "StaticObstacleEnv", "VerticalCREnv"]
