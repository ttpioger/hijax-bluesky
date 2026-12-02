"""Tests of the scenario generator (NumPy and shapely, no JAX)."""

import glob
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("shapely")

from scenario_checks import measure  # noqa: E402

from hijax_bluesky.scenario_gen import make_generator  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
SA = dict(n_obstacles=5, n_intruders=10)
MA = dict(n_obstacles=5, n_intruders=0, n_agents=10)


@pytest.mark.parametrize("path", sorted(glob.glob(str(GOLDEN / "[ms]a_*_straight.npz"))),
                         ids=lambda p: Path(p).stem)
def test_competition_mode_gives_the_reference_scenario(path):
    """Same seed, same bits as the scenario that the BlueSky environment made."""
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    kw = dict(MA, n_agents=meta["n_agents"]) if meta["kind"] == "ma" else SA
    sc = make_generator("competition", **kw).generate(np.random.default_rng(meta["seed"]))

    assert np.array_equal(np.array(sc.sector), d["sc_sector"])
    assert len(sc.obstacles) == len(d["sc_obstacle_nvert"])
    for i, o in enumerate(sc.obstacles):
        assert np.array_equal(np.array(o.vertices), d["sc_obstacles"][i, :d["sc_obstacle_nvert"][i]])
    assert [a.ac_id for a in sc.agents] == list(d["sc_agent_ids"])
    assert np.array_equal(np.array([a.start for a in sc.agents]), d["sc_agent_start"])
    assert np.array_equal(np.array([a.goal for a in sc.agents]), d["sc_agent_goal"])
    assert np.array_equal(np.array([a.heading for a in sc.agents]), d["sc_agent_heading"])
    assert np.array_equal(np.array([a.speed for a in sc.agents]), d["sc_agent_speed"])
    assert len(sc.intruder_routes) == len(d["sc_route_nwp"])
    for i, r in enumerate(sc.intruder_routes):
        assert np.array_equal(np.array(r.waypoints), d["sc_route_waypoints"][i, :d["sc_route_nwp"][i]])
    assert np.array_equal(np.array([r.speed for r in sc.intruder_routes]), d["sc_route_speed"])


@pytest.mark.parametrize("kw", [SA, MA], ids=["sa", "ma"])
def test_paper_mode_obeys_its_rules(kw):
    gen = make_generator("paper", **kw)
    for seed in range(100):
        m = measure(gen.generate(np.random.default_rng(seed)),
                    path_clearance_nm=gen.path_clearance_nm)
        where = f"seed {seed}: {m}"
        assert m["area_gap"] >= gen.area_gap_nm, where
        assert m["area_edge_gap"] >= gen.area_gap_nm, where
        assert m["start_in_area"] == 0 and m["goal_in_area"] == 0, where
        assert m["no_path"] == 0, where
        assert m["start_sep"] >= gen.agent_separation_nm, where
        assert m["goal_sep"] >= gen.goal_separation_nm, where
        # the spawn point goes through lat / lon and back: allow round-off
        assert m["spawn_sep"] >= gen.intruder_spawn_separation_nm - 1e-9, where
        assert m["max_intruder_speed"] <= 163.0, where


def test_paper_mode_is_deterministic():
    a = make_generator("paper", **SA).generate(np.random.default_rng(5))
    b = make_generator("paper", **SA).generate(np.random.default_rng(5))
    assert a == b


def test_unknown_mode():
    with pytest.raises(ValueError):
        make_generator("other")
