"""Test limits that depend on the JAX backend (CPU or GPU).

On a CPU, plain JAX gives the same bits as BlueSky, and the tests demand that.
A GPU uses other machine instructions and other ``sin`` / ``cos`` routines. Its
result differs by round-off. Measured on an NVIDIA A40 (job 230171, 2026-12-02):
most values 1e-16 to 3e-9, largest 4.6e-7 deg (bearing of ``qdrdist``).

User decision, 2026-12-03: on a GPU the tests do not demand the same bits. A
difference below ``GPU_LIMIT`` passes. Counters, flags and masks stay exact.
"""

import jax

GPU = jax.default_backend() != "cpu"
GPU_LIMIT = 1e-6


def at_least(limit):
    """Give the limit of a test: the CPU limit, or ``GPU_LIMIT`` on a GPU if that is larger."""
    return max(limit, GPU_LIMIT) if GPU else limit
