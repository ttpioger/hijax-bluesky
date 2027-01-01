"""float64 inside the calls of a wrapper. Optional (extra ``wrappers``).

JAX computes in float32 unless the program sets ``jax_enable_x64``. The flights of BlueSky need
float64. The classes of ``hijax_bluesky.gym`` and ``hijax_bluesky.zoo`` use ``float64`` on
``__init__``, ``reset``, ``step`` and ``render``, so a script needs no JAX line, and the setting of the rest of
the program does not change. ``__init__`` counts: a vector environment copies its scenarios to the
device there, and an array that JAX makes in float32 stays float32.

The classes of ``hijax_bluesky.extras`` do not use it. They follow the setting of the program.
"""

import functools

import jax


def float64(method):
    """Give ``method`` with ``jax_enable_x64`` on during each call, in this thread only."""
    @functools.wraps(method)
    def call(*args, **kwargs):
        with jax.enable_x64(True):
            return method(*args, **kwargs)
    return call
