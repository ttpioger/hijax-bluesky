"""Tasks: the environments of BlueSky Gym as data and pure JAX functions.

- ``base``: the interface of a task, and many episodes of a task as one batch.
- ``competition``: the competition task (single-agent and multi-agent).

The wrappers of ``hijax_bluesky.extras`` (Gymnasium, PettingZoo, Gymnasium
``VectorEnv``, Stable-Baselines3) work with each task.
"""
