"""``CompetitionEnv-v0``: the single-agent competition task (``hijax_bluesky.tasks.competition``)."""

from ...extras import gymnasium_env
from ...extras.precision import float64


class CompetitionEnv(gymnasium_env.CompetitionEnv):
    """``CompetitionEnv`` of BlueSky Gym on the JAX simulator, in float64.

    It has one more argument: ``mode``, the mode of the scenario generator. The default gives the
    scenarios of BlueSky Gym.
    """

    __init__ = float64(gymnasium_env.CompetitionEnv.__init__)
    reset = float64(gymnasium_env.CompetitionEnv.reset)
    step = float64(gymnasium_env.CompetitionEnv.step)
    render = float64(gymnasium_env.CompetitionEnv.render)
