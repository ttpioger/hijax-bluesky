"""The multi-agent competition environment, as ``bluesky_zoo.competition_v0``."""

from ..extras import zoo
from ..extras.precision import float64

__all__ = ["CompetitionZooEnv", "parallel_env"]


class CompetitionZooEnv(zoo.CompetitionZooEnv):
    """``CompetitionZooEnv`` of BlueSky Gym on the JAX simulator, in float64.

    It has one more argument: ``mode``, the mode of the scenario generator. The default gives the
    scenarios of BlueSky Gym.
    """

    metadata = {**zoo.CompetitionZooEnv.metadata, "name": "competition_v0"}

    __init__ = float64(zoo.CompetitionZooEnv.__init__)
    reset = float64(zoo.CompetitionZooEnv.reset)
    step = float64(zoo.CompetitionZooEnv.step)
    render = float64(zoo.CompetitionZooEnv.render)


def parallel_env(**kwargs):
    """Give the environment (the PettingZoo name for it)."""
    return CompetitionZooEnv(**kwargs)
