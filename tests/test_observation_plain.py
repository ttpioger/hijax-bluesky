"""The observation in plain JAX (no ``jit``) on recorded BlueSky states.

``test_zoo.py`` and ``test_gym.py`` compare the observation of the wrappers.
There the state comes from the JAX simulator, so its round-off is in the
result. Here the state is the BlueSky record (``lat``, ``lon``, ``hdg``,
``tas`` of the golden episode, at the second of the observation). Thus only
``extras/observations.py`` is under test.

Measured on 2026-12-02 (jax 0.12.1, CPU, float64, plain JAX), all 21 files:

- MA (12 files, 5498 observations, 838,202 values): 902 values are not the
  same bits (0.11 %). Largest difference 1.1e-15 (``sector_point_distance``).
- SA (9 files, 309 observations, 40,479 values): 48 values are not the same
  bits (0.12 %). Largest difference 7.8e-16.
- ``airspeed``, ``obstacle_radius`` and ``inside_sector``: the same bits.

So the port is not bit-identical. The cause was not examined per value. A known
cause: ``jnp.sin``, ``jnp.cos`` and ``jnp.arctan2`` give another last bit than
the C library at rare inputs (see ``CLAUDE.md``, answers of step 4).

The reference observation calls the compiled BlueSky function
(``geo.kwikqdrdist_compiled``). With the Python formula (``geo.kwikqdrdist``)
about 90 % of the distance and bearing values had other bits (largest 3.9e-13).

Limits: ``MAX_DIFF`` is about 10 times the largest measured difference.
``MAX_SHARE`` is about 10 times the measured share of unequal values.
Approved by the user 2026-12-03.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("shapely")

from hijax_bluesky import env  # noqa: E402
from hijax_bluesky.extras.observations import ObsParams, observe, static_np  # noqa: E402
from hijax_bluesky.polygon import point_in_polygon  # noqa: E402
from backend import GPU, at_least  # noqa: E402
from replay import scenario_of, setup  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
OBS_FILES = sorted(p.name for p in GOLDEN.glob("obs_*.npz"))
SAME_BITS = ("airspeed", "inside_sector")
# ``obstacle_radius`` comes from NumPy ``hypot`` in ``static_np``. It differs by one last bit
# (2.2e-16) on another CPU (DAIC, AMD EPYC, 2026-12-02). One obstacle repeats in each record,
# so the key is not in the bit counts. ``MAX_DIFF`` applies to it. User decision, 2026-12-03.
NO_BIT_COUNT = ("obstacle_radius",)
MAX_DIFF = 1e-14
MAX_SHARE = 0.01


def plain_differences(o, d):
    """Give ``{key: (largest difference, unequal values, values)}`` of one episode."""
    single = d["actions"].ndim == 2
    n = d["lat"].shape[1]
    scenario = scenario_of(d)
    sc, params, _ = setup(d, n_aircraft=n, n_areas=5, n_area_vertices=16)
    static = static_np(scenario, 5, 12)
    base = env.reset(sc, params)
    keys = [str(k) for k in o["obs_keys"]]
    reached = d["metrics"][:, :, 2] == 1          # column 2 = waypoint_reached

    def obs_at(second, traffic):
        ac = base.ac._replace(lat=jnp.asarray(d["lat"][second]), lon=jnp.asarray(d["lon"][second]),
                              hdg=jnp.asarray(d["hdg"][second]), tas=jnp.asarray(d["tas"][second]))
        outside = ~point_in_polygon(ac.lat, ac.lon, sc.sector, sc.sector_nvert)
        out = observe(base._replace(ac=ac, outside=outside), sc, static, ObsParams(),
                      alive=jnp.asarray(traffic))
        return {k: np.asarray(v) for k, v in out.items()}

    result = {k: [0.0, 0, 0] for k in keys}
    for r, t in enumerate(o["obs_decision"]):
        t = int(t)
        if t < 0:                                  # the reset
            got = obs_at(0, d["alive"][0] > 0)
            rows = [(i, got) for i in range(n if not single else 1)]
        elif single:                               # SA: the traffic never changes
            rows = [(0, obs_at(int(d["decision_end_second"][t]), np.ones(n, bool)))]
        else:
            k0, k1 = int(d["decision_start_second"][t]), int(d["decision_end_second"][t])
            # after the decision: the aircraft that reached the goal at k1 are removed
            end = obs_at(k1, (d["alive"][k1] > 0) & ~reached[k1])
            rows = []
            for i in range(n):
                if d["terminated"][t, i] < 0:
                    continue
                if d["terminated"][t, i] == 1:     # the observation of the capture second
                    kc = min(k for k in range(k0 + 1, k1 + 1) if reached[k, i])
                    rows.append((i, obs_at(kc, d["alive"][kc] > 0)))
                else:
                    rows.append((i, end))
        for i, got in rows:
            for k in keys:
                want = o[f"obs_{k}"][r][i]
                assert not np.isnan(want).any(), f"record {r}, aircraft {i}, {k}: no BlueSky value"
                res = result[k]
                res[0] = max(res[0], float(np.abs(got[k][i] - want).max()))
                res[1] += int((got[k][i] != want).sum())
                res[2] += want.size
    return result


def test_twenty_one_observation_files():
    assert len(OBS_FILES) == 21, "tests/golden/obs_*.npz are part of the repo (12 MA, 9 SA)"


@pytest.mark.skipif(not OBS_FILES, reason="no tests/golden/obs_*.npz")
@pytest.mark.parametrize("name", OBS_FILES or ["none"])
def test_plain_observation_on_bluesky_states(golden, name):
    o, d = golden(name), golden(name[len("obs_"):])
    o, d = {k: o[k] for k in o.files}, {k: d[k] for k in d.files}
    result = plain_differences(o, d)
    assert sum(r[2] for r in result.values()) > 1000
    max_diff = at_least(MAX_DIFF)
    over = {k: f"{r[0]:.3e}" for k, r in result.items() if r[0] > max_diff}
    assert not over, f"largest differences above {max_diff}: {over}"
    if GPU:        # no bit counts on a GPU (see backend.py)
        return
    for key in SAME_BITS:
        assert result[key][1] == 0, f"{key}: {result[key][1]} values with other bits"
    counted = [r for k, r in result.items() if k not in NO_BIT_COUNT]
    unequal, total = sum(r[1] for r in counted), sum(r[2] for r in counted)
    assert unequal <= MAX_SHARE * total, f"{unequal} of {total} values have other bits"
