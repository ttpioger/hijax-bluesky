"""Comparison of two pytrees of arrays, leaf by leaf."""

import jax
import numpy as np


def differences(got, want, select=None):
    """Give ``{leaf name: difference}`` for the leaves that are not equal.

    A float leaf gives the largest absolute difference. Another leaf gives the
    number of unequal values. ``select`` is applied to each leaf first.
    """
    out = {}
    a, b = jax.tree_util.tree_leaves_with_path(got), jax.tree_util.tree_leaves_with_path(want)
    assert len(a) == len(b), "the trees have different structures"
    for (path, x), (_, y) in zip(a, b):
        if jax.dtypes.issubdtype(getattr(x, "dtype", np.float64), jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        x, y = np.asarray(x), np.asarray(y)
        if select is not None:
            x, y = select(x), select(y)
        assert x.shape == y.shape, f"{jax.tree_util.keystr(path)}: shapes {x.shape} and {y.shape}"
        if x.dtype.kind == "f":
            assert not (np.isnan(x).any() or np.isnan(y).any()), f"{jax.tree_util.keystr(path)}: NaN"
            diff = float(np.abs(x - y).max()) if x.size else 0.0
        else:
            diff = int(np.sum(x != y))
        if diff:
            out[jax.tree_util.keystr(path)] = diff
    return out


def merge(total, new):
    for name, value in new.items():
        total[name] = max(total.get(name, 0), value)
    return total
