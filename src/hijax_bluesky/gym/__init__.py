"""The BlueSky Gym interface on the JAX simulator. Optional (extras ``scenario`` and ``wrappers``).

Change the import lines of a BlueSky Gym script and keep the rest:

    import gymnasium as gym
    import hijax_bluesky.gym as bluesky_gym          # was: import bluesky_gym

    bluesky_gym.register_envs()
    env = gym.make("MergeEnv-v0")
    obs, info = env.reset(seed=3)

- ``envs``: the environment classes, with the names and the arguments of ``bluesky_gym.envs``.
- ``vector``: the same environments as one batch, for ``gymnasium.make_vec``.
- ``utils.logger``: the CSV callback of BlueSky Gym (extra ``sb3``).
- The PettingZoo environments are in ``hijax_bluesky.zoo``.

The environments compute in float64. The JAX setting of the program does not change.

Differences to BlueSky Gym: ``render()`` gives a picture in each environment, and the two points of
``vector``. The README has the complete list. This module does not import JAX.
"""

from gymnasium.envs.registration import register, registry

__all__ = ["ENVS", "register_envs"]

# id -> module in ``envs``, class, step limit of BlueSky Gym (None: the environment ends on simulated time)
ENVS = {
    "DescentEnv-v0": ("descent_env", "DescentEnv", 300),
    "PlanWaypointEnv-v0": ("plan_waypoint_env", "PlanWaypointEnv", 300),
    "HorizontalCREnv-v0": ("horizontal_cr_env", "HorizontalCREnv", 300),
    "VerticalCREnv-v0": ("vertical_cr_env", "VerticalCREnv", 300),
    "SectorCREnv-v0": ("sector_cr_env", "SectorCREnv", 200),
    "StaticObstacleEnv-v0": ("static_obstacle_env", "StaticObstacleEnv", 100),
    "MergeEnv-v0": ("merge_env", "MergeEnv", 50),
    "CompetitionEnv-v0": ("competition_env", "CompetitionEnv", None),
}


def register_envs(namespace=None):
    """Register the environments with Gymnasium, under the ids of BlueSky Gym.

    namespace: a text before the id. ``"hijax"`` gives ``"hijax/MergeEnv-v0"``. Use it in a
    program that registers BlueSky Gym too: with equal ids the last registration wins, and
    Gymnasium gives a warning. A second call with the same namespace does nothing.
    """
    for name, (module, cls, limit) in ENVS.items():
        env_id = name if namespace is None else f"{namespace}/{name}"
        entry_point = f"hijax_bluesky.gym.envs.{module}:{cls}"
        if env_id in registry and registry[env_id].entry_point == entry_point:
            continue
        register(id=env_id, entry_point=entry_point, max_episode_steps=limit,
                 vector_entry_point=f"hijax_bluesky.gym.vector:{cls.removesuffix('Env')}VectorEnv")
