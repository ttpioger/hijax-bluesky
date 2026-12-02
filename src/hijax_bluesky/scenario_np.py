"""Convert a ``scenario_gen.Scenario`` to padded NumPy arrays. Runs outside ``jit``."""

import numpy as np

from .types import ScenarioArrays

MAX_AIRCRAFT = 20
MAX_AREAS = 8
MAX_AREA_VERTICES = 8
MAX_SECTOR_VERTICES = 16
MAX_ROUTE_WAYPOINTS = 4


def _check(name, count, maximum):
    if count > maximum:
        raise ValueError(f"The scenario has {count} {name}. The maximum is {maximum}.")


def spawn_heading(point1, point2):
    """Heading [deg] of an intruder at its spawn point, to its first waypoint.

    Copy of ``get_hdg`` (``bluesky_gym/envs/common/functions.py:150-176``).
    """
    lat1, lon1 = np.radians(np.array(point1))
    lat2, lon2 = np.radians(np.array(point2))
    delta_lon = lon2 - lon1
    x = np.sin(delta_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    hdg = np.degrees(np.arctan2(x, y))
    return (hdg + 360) % 360


def to_arrays(scenario, n_aircraft=MAX_AIRCRAFT, n_areas=MAX_AREAS,
              n_area_vertices=MAX_AREA_VERTICES, n_sector_vertices=MAX_SECTOR_VERTICES,
              n_route_waypoints=None, dtype=np.float64):
    """Give the scenario as ``ScenarioArrays`` with the given (maximum) sizes.

    Raises ``ValueError`` if the scenario is larger than a size.
    Padding aircraft are copies of the first aircraft with ``ac_mask`` False.
    Padding vertices are zeros. A padding area has 0 vertices.

    Aircraft order: the agents, then the intruders (one per route), then padding.
    An intruder starts at the first point of its route, with the heading to
    the second point. Its route arrays hold the points after the first. The
    goal of an intruder is a copy of the goal of the first agent (not used).
    ``n_route_waypoints`` None: 0 if the scenario has no route, else
    ``MAX_ROUTE_WAYPOINTS``. With 0 the simulator skips the route logic.
    """
    agents = scenario.agents
    routes = scenario.intruder_routes
    if not agents:
        raise ValueError("The scenario has no aircraft.")
    if n_route_waypoints is None:
        n_route_waypoints = MAX_ROUTE_WAYPOINTS if routes else 0
    n_real = len(agents) + len(routes)
    _check("aircraft", n_real, n_aircraft)
    for i, r in enumerate(routes):
        if len(r.waypoints) < 2:
            raise ValueError(f"Route {i} has fewer than 2 points.")
        _check(f"waypoints in route {i}", len(r.waypoints) - 1, n_route_waypoints)
    _check("areas", len(scenario.obstacles), n_areas)
    _check("sector vertices", len(scenario.sector), n_sector_vertices)

    def per_aircraft(get, get_route=None):
        out = np.full(n_aircraft, get(agents[0]), dtype)
        out[:len(agents)] = [get(a) for a in agents]
        if get_route is not None:
            out[len(agents):n_real] = [get_route(r) for r in routes]
        return out

    ac_mask = np.zeros(n_aircraft, bool)
    ac_mask[:n_real] = True
    agent_mask = np.zeros(n_aircraft, bool)
    agent_mask[:len(agents)] = True

    # BlueSky wraps a waypoint when it stores it (``route.py:849-850``). This changes bits.
    route_lat = np.zeros((n_aircraft, n_route_waypoints), dtype)
    route_lon = np.zeros((n_aircraft, n_route_waypoints), dtype)
    route_nwp = np.zeros(n_aircraft, np.int32)
    for i, r in enumerate(routes, start=len(agents)):
        wps = np.asarray(r.waypoints[1:], np.float64)
        route_lat[i, :len(wps)] = (wps[:, 0] + 90.0) % 180.0 - 90.0
        route_lon[i, :len(wps)] = (wps[:, 1] + 180.0) % 360.0 - 180.0
        route_nwp[i] = len(wps)

    areas = np.zeros((n_areas, n_area_vertices, 2), dtype)
    area_nvert = np.zeros(n_areas, np.int32)
    for i, obstacle in enumerate(scenario.obstacles):
        _check(f"vertices in area {i}", len(obstacle.vertices), n_area_vertices)
        areas[i, :len(obstacle.vertices)] = obstacle.vertices
        area_nvert[i] = len(obstacle.vertices)

    sector = np.zeros((n_sector_vertices, 2), dtype)
    sector[:len(scenario.sector)] = scenario.sector

    return ScenarioArrays(
        start_lat=per_aircraft(lambda a: a.start[0], lambda r: r.waypoints[0][0]),
        start_lon=per_aircraft(lambda a: a.start[1], lambda r: r.waypoints[0][1]),
        start_hdg=per_aircraft(lambda a: a.heading,
                               lambda r: spawn_heading(r.waypoints[0], r.waypoints[1])),
        start_cas=per_aircraft(lambda a: a.speed, lambda r: r.speed),
        goal_lat=per_aircraft(lambda a: a.goal[0]),
        goal_lon=per_aircraft(lambda a: a.goal[1]),
        ac_mask=ac_mask,
        agent_mask=agent_mask,
        route_lat=route_lat,
        route_lon=route_lon,
        route_nwp=route_nwp,
        areas=areas,
        area_nvert=area_nvert,
        sector=sector,
        sector_nvert=np.asarray(len(scenario.sector), np.int32),
    )


def stack(scenarios):
    """Give a pool: one ``ScenarioArrays`` with a leading axis over the given scenarios.

    All scenarios must have the same padded sizes.
    """
    scenarios = list(scenarios)
    if not scenarios:
        raise ValueError("The pool has no scenario.")
    for field in ScenarioArrays._fields:
        shapes = {np.shape(getattr(sc, field)) for sc in scenarios}
        if len(shapes) > 1:
            raise ValueError(f"The scenarios have different sizes of '{field}': {sorted(shapes)}.")
    return ScenarioArrays(*(np.stack([getattr(sc, f) for sc in scenarios]) for f in ScenarioArrays._fields))
