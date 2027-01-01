"""``MergeEnv-v0``: merge into a stream of 19 aircraft. The task is ``hijax_bluesky.tasks.merge``."""

from ...tasks.merge import MergeTask
from .common import BlueSkyEnv


class MergeEnv(BlueSkyEnv):
    """``MergeEnv`` of BlueSky Gym on the JAX simulator."""

    def __init__(self, render_mode=None):
        super().__init__(MergeTask(max_steps=None), render_mode)
