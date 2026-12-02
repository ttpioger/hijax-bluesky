"""Checks of the converter from a ``Scenario`` to padded arrays."""

import numpy as np
import pytest

from hijax_bluesky import scenario_np
from replay import scenario_of


@pytest.fixture(scope="module")
def scenario(golden):
    return scenario_of(golden("ma_n10_seed0_straight.npz"))


def test_values_and_padding(golden, scenario):
    d = golden("ma_n10_seed0_straight.npz")
    sc = scenario_np.to_arrays(scenario)
    assert sc.start_lat.shape == (20,) and sc.areas.shape == (8, 8, 2) and sc.sector.shape == (16, 2)
    assert sc.ac_mask.tolist() == [True] * 10 + [False] * 10
    assert np.array_equal(sc.start_lat[:10], d["sc_agent_start"][:, 0])
    assert np.array_equal(sc.start_lon[:10], d["sc_agent_start"][:, 1])
    assert np.array_equal(sc.goal_lat[:10], d["sc_agent_goal"][:, 0])
    assert np.array_equal(sc.goal_lon[:10], d["sc_agent_goal"][:, 1])
    assert np.array_equal(sc.start_hdg[:10], d["sc_agent_heading"])
    assert np.array_equal(sc.start_cas[:10], d["sc_agent_speed"])
    assert np.array_equal(sc.area_nvert, list(d["sc_obstacle_nvert"]) + [0, 0, 0])
    for i, n in enumerate(d["sc_obstacle_nvert"]):
        assert np.array_equal(sc.areas[i, :n], d["sc_obstacles"][i, :n])
    assert int(sc.sector_nvert) == len(d["sc_sector"])
    assert np.array_equal(sc.sector[:sc.sector_nvert], d["sc_sector"])
    assert all(np.isfinite(np.asarray(a, float)).all() for a in sc)


@pytest.mark.parametrize("sizes", [{"n_aircraft": 9}, {"n_areas": 4}, {"n_area_vertices": 7},
                                   {"n_sector_vertices": 6}])
def test_error_above_the_maximum(scenario, sizes):
    with pytest.raises(ValueError, match="maximum"):
        scenario_np.to_arrays(scenario, **sizes)
