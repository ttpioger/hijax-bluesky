"""hijax-bluesky: a simulator in JAX for the BlueSky Gym air traffic tasks.

The package root imports no module, so ``import hijax_bluesky`` does not start
JAX. Import the module that you need:

- ``hijax_bluesky.env``: one episode (``reset``, ``step``).
- ``hijax_bluesky.batch``: many episodes at once, with auto-reset.
- ``hijax_bluesky.scenario_np``, ``hijax_bluesky.scenario_gen``: scenarios.
- ``hijax_bluesky.extras``: observation, default reward and wrappers (optional).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hijax-bluesky")
except PackageNotFoundError:        # the source tree, not installed
    __version__ = "0.0.0"
