"""Convert a ``scenario_gen.Scenario`` to padded NumPy arrays. Runs outside ``jit``."""

import numpy as np

from .types import ScenarioArrays

MAX_AIRCRAFT = 20
MAX_AREAS = 8
MAX_AREA_VERTICES = 8
MAX_SECTOR_VERTICES = 16


def _check(name, count, maximum):
    if count > maximum:
        raise ValueError(f"The scenario has {count} {name}. The maximum is {maximum}.")


def to_arrays(scenario, n_aircraft=MAX_AIRCRAFT, n_areas=MAX_AREAS,
              n_area_vertices=MAX_AREA_VERTICES, n_sector_vertices=MAX_SECTOR_VERTICES,
              dtype=np.float64):
    """Give the scenario as ``ScenarioArrays`` with the given (maximum) sizes.

    Raises ``ValueError`` if the scenario is larger than a size.
    Padding aircraft are copies of the first aircraft with ``ac_mask`` False.
    Padding vertices are zeros. A padding area has 0 vertices.
    """
    if scenario.intruder_routes:
        raise NotImplementedError("Intruder routes are not ported yet (step 6).")
    agents = scenario.agents
    if not agents:
        raise ValueError("The scenario has no aircraft.")
    _check("aircraft", len(agents), n_aircraft)
    _check("areas", len(scenario.obstacles), n_areas)
    _check("sector vertices", len(scenario.sector), n_sector_vertices)

    def per_aircraft(get):
        out = np.full(n_aircraft, get(agents[0]), dtype)
        out[:len(agents)] = [get(a) for a in agents]
        return out

    ac_mask = np.zeros(n_aircraft, bool)
    ac_mask[:len(agents)] = True

    areas = np.zeros((n_areas, n_area_vertices, 2), dtype)
    area_nvert = np.zeros(n_areas, np.int32)
    for i, obstacle in enumerate(scenario.obstacles):
        _check(f"vertices in area {i}", len(obstacle.vertices), n_area_vertices)
        areas[i, :len(obstacle.vertices)] = obstacle.vertices
        area_nvert[i] = len(obstacle.vertices)

    sector = np.zeros((n_sector_vertices, 2), dtype)
    sector[:len(scenario.sector)] = scenario.sector

    return ScenarioArrays(
        start_lat=per_aircraft(lambda a: a.start[0]),
        start_lon=per_aircraft(lambda a: a.start[1]),
        start_hdg=per_aircraft(lambda a: a.heading),
        start_cas=per_aircraft(lambda a: a.speed),
        goal_lat=per_aircraft(lambda a: a.goal[0]),
        goal_lon=per_aircraft(lambda a: a.goal[1]),
        ac_mask=ac_mask,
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
