"""The environments of ``hijax_bluesky.gym`` as one batch, for ``gymnasium.make_vec``.

``gymnasium.make_vec("MergeEnv-v0", num_envs=64)`` gives a class of this module. It flies all episodes
in one compiled call per step, in float64. Each episode is the flight of the single environment.

Two differences to ``make_vec`` with BlueSky Gym (``vectorization_mode="sync"`` has none of them):

- An episode that ends starts again in the same step (``AutoresetMode.SAME_STEP``). The last
  observation and info are in ``info["final_obs"]`` and ``info["final_info"]``.
- Each reset draws one of ``n_scenarios`` scenarios, which are made once. Scenario ``k`` is that of
  ``reset(seed=pool_seed + k)`` of the single environment. ``env.scenario_id`` gives ``k`` for each
  episode. ``reset(seed=...)`` fixes which scenarios are drawn.

Arguments of each class: ``num_envs``, ``n_scenarios`` (256), ``pool_seed`` (0), ``max_episode_steps``
and the arguments of the single environment. ``max_episode_steps`` has the values of
``gymnasium.make``: None is the limit of BlueSky Gym, -1 is no limit.
"""

from ..extras import vector_env
from ..extras.precision import float64
from ..tasks.base import stack
from ..tasks.competition import make_task
from ..tasks.horizontal_cr import HorizontalCRTask
from ..tasks.merge import MergeTask
from ..tasks.plan_waypoint import PlanWaypointTask
from ..tasks.sector_cr import SectorCRTask
from ..tasks.static_obstacle import StaticObstacleTask
from ..tasks.vertical import DescentTask, VerticalCRTask

__all__ = ["CompetitionVectorEnv", "DescentVectorEnv", "HorizontalCRVectorEnv", "MergeVectorEnv",
           "PlanWaypointVectorEnv", "SectorCRVectorEnv", "StaticObstacleVectorEnv", "VerticalCRVectorEnv"]


def check_limit(max_episode_steps):
    """Give an error for a limit that ``gymnasium.make`` does not accept."""
    if max_episode_steps not in (None, -1) and max_episode_steps < 1:
        raise ValueError(f"max_episode_steps is {max_episode_steps}. It must be 1 or more, -1 (no limit) "
                         "or None (the limit of BlueSky Gym).")


class BlueSkyVectorEnv(vector_env.TaskVectorEnv):
    """``num_envs`` episodes of one task as a batch. A subclass gives ``task_class``."""

    task_class = None

    @float64
    def __init__(self, num_envs=1, max_episode_steps=None, render_mode=None, n_scenarios=256, pool_seed=0,
                 **task_args):
        check_limit(max_episode_steps)
        if max_episode_steps is not None:
            task_args["max_steps"] = None if max_episode_steps == -1 else int(max_episode_steps)
        task = self.task_class(**task_args)
        pool = stack([task.generate(task.streams(pool_seed + k)) for k in range(n_scenarios)])
        super().__init__(task, num_envs, pool=pool, render_mode=render_mode)

    reset = float64(vector_env.TaskVectorEnv.reset)
    step = float64(vector_env.TaskVectorEnv.step)
    render = float64(vector_env.TaskVectorEnv.render)


class DescentVectorEnv(BlueSkyVectorEnv):
    task_class = DescentTask


class PlanWaypointVectorEnv(BlueSkyVectorEnv):
    task_class = PlanWaypointTask


class HorizontalCRVectorEnv(BlueSkyVectorEnv):
    task_class = HorizontalCRTask


class VerticalCRVectorEnv(BlueSkyVectorEnv):
    task_class = VerticalCRTask


class SectorCRVectorEnv(BlueSkyVectorEnv):
    task_class = SectorCRTask


class StaticObstacleVectorEnv(BlueSkyVectorEnv):
    task_class = StaticObstacleTask


class MergeVectorEnv(BlueSkyVectorEnv):
    task_class = MergeTask


class CompetitionVectorEnv(vector_env.CompetitionVectorEnv):
    """``num_envs`` single-agent competition episodes as a batch.

    scenario: one ``Scenario`` for all episodes, as in the single environment.
    """

    @float64
    def __init__(self, num_envs=1, max_episode_steps=None, render_mode=None, scenario=None, n_scenarios=256,
                 pool_seed=0, n_intruders=10, n_obstacles=5, mode="competition", **task_args):
        check_limit(max_episode_steps)
        if max_episode_steps not in (None, -1):
            raise ValueError("The batch of CompetitionEnv-v0 has no step limit: its episodes end on simulated "
                             "time (episode_time_limit, in seconds). Use that argument, or "
                             'make_vec(..., vectorization_mode="sync") with max_episode_steps.')
        if scenario is not None:
            scenarios = [scenario]
        else:
            task = make_task("sa", 1 + n_intruders, n_obstacles, mode, **task_args)
            scenarios = [task.generator.generate(task.streams(pool_seed + k)) for k in range(n_scenarios)]
        super().__init__(num_envs, scenarios=scenarios, n_intruders=n_intruders, n_obstacles=n_obstacles,
                         mode=mode, render_mode=render_mode, **task_args)

    reset = float64(vector_env.CompetitionVectorEnv.reset)
    step = float64(vector_env.CompetitionVectorEnv.step)
    render = float64(vector_env.CompetitionVectorEnv.render)
