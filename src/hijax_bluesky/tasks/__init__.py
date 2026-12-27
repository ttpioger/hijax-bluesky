"""Tasks: the environments of BlueSky Gym as data and pure JAX functions.

- ``base``: the interface of a task, and many episodes of a task as one batch.
- ``competition``: the competition task (single-agent and multi-agent).
- ``plan_waypoint``, ``static_obstacle``, ``sector_cr`` (single-agent and
  multi-agent), ``horizontal_cr`` and ``merge``: the BlueSky Gym environments
  of these names.
- ``obs``: observation parts that the tasks share. ``gen``: NumPy helpers of the
  scenario generators.

The wrappers of ``hijax_bluesky.extras`` (Gymnasium, PettingZoo, Gymnasium
``VectorEnv``, Stable-Baselines3) work with each task.
"""
