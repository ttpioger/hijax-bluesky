"""``SectorCREnv-v0``: leave a busy sector at a waypoint. The task is ``hijax_bluesky.tasks.sector_cr``."""

from ...tasks.sector_cr import SectorCRTask
from .common import BlueSkyEnv


class SectorCREnv(BlueSkyEnv):
    """``SectorCREnv`` of BlueSky Gym on the JAX simulator. ac_density_mode: "normal" or "uniform"."""

    def __init__(self, render_mode=None, ac_density_mode="normal"):
        super().__init__(SectorCRTask(ac_density_mode=ac_density_mode, max_steps=None), render_mode)
