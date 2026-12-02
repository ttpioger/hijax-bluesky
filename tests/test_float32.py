"""float32 check. The code takes its number type from the scenario arrays.

Tested here: with float32 scenario arrays, each float value of the state, the
events and the per-second values is float32 (no silent float64), in plain JAX
and with ``jit``, and a full episode runs with finite values.

Not tested here, only measured: the difference to BlueSky (float64). float32 is
not a fidelity mode. Measured on 2026-12-02 (jax 0.12.1, CPU, ``jit``, float32
scenario arrays, against the 21 float64 episode records):

- MA, 12 episodes: latitude 0.0019 deg and longitude 0.0018 deg (about 210 m),
  heading 0.014 deg, TAS 0.051 m/s, distance flown 180 m. The counters differ
  in 8 of the 12 episodes. The goal capture differs for 3 aircraft (3 episodes).
- SA, 9 episodes. Agent: latitude and longitude 0.0015 deg, heading 0.0055 deg,
  TAS 0.049 m/s. Intruders: latitude 0.023 deg, longitude 0.034 deg (about
  2.5 km), heading 1.7 deg. In 1 episode the counters and the end differ.
- With ``jax_enable_x64`` off the values are float32 too. The results are near
  those above, but not the same bits.

Use float32 for speed (a GPU). Use float64 to get the flights of BlueSky.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hijax_bluesky import env
from replay import setup


def float_types(tree):
    return {str(jnp.asarray(x).dtype) for x in jax.tree.leaves(tree)
            if jnp.asarray(x).dtype.kind == "f"}


@pytest.mark.parametrize("name", ["ma_n10_seed0_random.npz", "sa_seed0_random.npz"])
def test_float32_scenario_gives_float32_values(golden, name):
    d = golden(name)
    d = {k: d[k] for k in d.files}
    sc, params, _ = setup(d, dtype=np.float32)
    state = env.reset(sc, params)
    assert float_types(state) == {"float32"}
    n = sc.ac_mask.shape[0]
    assert float_types(env.step(state, sc, np.full((n, 2), 0.5, np.float32), params)) == {"float32"}
    assert float_types(env.substep(state, sc, params)[1]) == {"float32"}
    step = jax.jit(partial(env.step, params=params))
    rng = np.random.default_rng(0)
    for _ in range(300):
        state, events, done = step(state, sc, rng.uniform(-1, 1, (n, 2)))   # a float64 action
    assert float_types((state, events, done)) == {"float32"}
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(state))
    assert bool(done.episode) and float(state.time) == 3000.0
