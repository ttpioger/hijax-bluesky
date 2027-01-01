"""The multi-agent sector environment, as ``bluesky_zoo.sector_cr_v0``."""

from ..extras.precision import float64
from ..extras.zoo import TaskParallelEnv
from ..tasks.sector_cr import SectorCRZooTask

__all__ = ["SectorCR"]


class SectorCR(TaskParallelEnv):
    """``SectorCR`` of BlueSky Gym on the JAX simulator, in float64. It has no step limit, as the reference."""

    metadata = {**TaskParallelEnv.metadata, "name": "sector_cr_v0"}

    @float64
    def __init__(self, render_mode=None, n_agents=10):
        super().__init__(SectorCRZooTask(n_agents=n_agents), render_mode)

    reset = float64(TaskParallelEnv.reset)
    step = float64(TaskParallelEnv.step)
    render = float64(TaskParallelEnv.render)
