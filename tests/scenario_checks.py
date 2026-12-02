"""Checks of one scenario against the rules of mode "paper". Used by the tests."""

import math

from shapely.geometry import Point, Polygon

from hijax_bluesky.scenario_gen import _latlon_to_nm


def measure(scenario, path_clearance_nm=2.5):
    """Give the geometric facts of a scenario. Distances are in NM."""
    c = scenario.center
    nm = lambda ll: _latlon_to_nm(c, ll)
    sector = Polygon([nm(v) for v in scenario.sector])
    areas = [Polygon([nm(v) for v in o.vertices]) for o in scenario.obstacles]
    starts = [nm(a.start) for a in scenario.agents]
    goals = [nm(a.goal) for a in scenario.agents]
    spawns = [nm(r.waypoints[0]) for r in scenario.intruder_routes]

    def min_pair(points):
        return min((math.dist(p, q) for i, p in enumerate(points) for q in points[i + 1:]),
                   default=math.inf)

    free = sector.buffer(-path_clearance_nm)
    for a in areas:
        free = free.difference(a.buffer(path_clearance_nm))
    parts = list(free.geoms) if hasattr(free, "geoms") else [free]
    return {
        "n_areas": len(areas),
        "area_gap": min((a.distance(b) for i, a in enumerate(areas) for b in areas[i + 1:]),
                        default=math.inf),
        "area_edge_gap": min((a.distance(sector.exterior) for a in areas), default=math.inf),
        "start_in_area": sum(any(a.contains(Point(s)) for a in areas) for s in starts),
        "goal_in_area": sum(any(a.contains(Point(g)) for a in areas) for g in goals),
        "no_path": sum(not any(p.contains(Point(s)) and p.contains(Point(g)) for p in parts)
                       for s, g in zip(starts, goals)),
        "start_sep": min_pair(starts),
        "goal_sep": min_pair(goals),
        "spawn_sep": min((math.dist(s, a) for s in spawns for a in starts), default=math.inf),
        "max_intruder_speed": max((r.speed for r in scenario.intruder_routes), default=0.0),
    }
