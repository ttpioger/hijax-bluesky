"""Test limits that depend on the JAX backend (CPU or GPU).

On a CPU, plain JAX gives the same bits as BlueSky, and the tests demand that.
A GPU uses other machine instructions and other ``sin`` / ``cos`` routines. Its
result differs by round-off. Measured on an NVIDIA A40 (job 230171, 2026-12-02):
most values 1e-16 to 3e-9, largest 4.6e-7 deg (bearing of ``qdrdist``).

User decision, 2026-12-03: on a GPU the tests do not demand the same bits. A
difference below ``GPU_LIMIT`` passes. Counters, flags and masks stay exact.
"""

import jax
import numpy as np

GPU = jax.default_backend() != "cpu"
GPU_LIMIT = 1e-6


def at_least(limit):
    """Give the limit of a test: the CPU limit, or ``GPU_LIMIT`` on a GPU if that is larger."""
    return max(limit, GPU_LIMIT) if GPU else limit


# The scenario generators of the tasks are NumPy code, and the recorded scenarios come from a CPU
# without AVX-512 (laptop, i7-8750H). With AVX-512, NumPy uses other routines for the functions
# below, and a result can differ by 1 ulp (unit in the last place). Measured on the DAIC node cor1
# (Xeon Gold 6242; jobs 328588, 328650, 328937): ``np.arcsin`` gives 1 ulp more for one argument,
# 3 scenarios differ by 7.1e-15 deg, and BlueSky on that node gives the bits of the port on that node.
# User decision, 2026-12-27: the scenario test is exact where NumPy does not use AVX-512; with
# AVX-512 the limit is 10 times the measured value, rounded up to one digit.
SCENARIO_LIMIT_AVX512 = 8e-14
GENERATOR_FUNCTIONS = "^(arcsin|arctan2|sin|cos|exp|power)$"


def numpy_uses_avx512(info=None):
    """Tell if NumPy uses an AVX-512 version of a function that the scenario generators call.

    info: the result of ``np.lib.introspect.opt_func_info`` (default: asked from NumPy).
    """
    if info is None:
        info = np.lib.introspect.opt_func_info(func_name=GENERATOR_FUNCTIONS, signature="d")
    used = [version["current"] for signatures in info.values() for version in signatures.values()]
    return any("X86_V4" in name or "AVX512" in name for name in used)


def scenario_limit():
    """Give the limit of the scenario test: 0 (same bits), or ``SCENARIO_LIMIT_AVX512``."""
    return SCENARIO_LIMIT_AVX512 if numpy_uses_avx512() else 0.0
