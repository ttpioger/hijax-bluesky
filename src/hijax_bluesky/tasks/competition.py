"""The competition task: fly to a goal in a sector with restricted areas and traffic.

Two kinds, as the two reference environments:

- "sa": ``CompetitionEnv`` (``bluesky_gym/envs/competition_env.py``). Aircraft 0
  is the agent. The other aircraft are intruders on fixed routes.
- "ma": ``CompetitionZooEnv`` (``bluesky_zoo/competition/competition.py``).
  Each aircraft is an agent.

Array sizes of the task: ``n_aircraft`` aircraft, ``n_obstacles`` areas with
``MAX_AREA_VERTICES`` vertices, ``scenario_np.MAX_SECTOR_VERTICES`` sector
vertices and, for "sa", ``scenario_np.MAX_ROUTE_WAYPOINTS`` route waypoints. A
scenario that needs more vertices or waypoints gets larger arrays; JAX then
compiles one more time.

The scenario generator needs shapely (extra ``scenario``).
"""

import functools
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import lax

from .. import env as core
from .. import scenario_np
from ..extras import batch_env
from ..extras.base_reward import RewardWeights
from ..extras.batch_env import DECISIONS, EnvPool
from ..extras.decisions import MAX_AREA_VERTICES, N_SECTOR_POINTS
from ..extras.observations import OBS_KEYS, ObsParams, observe, static_np
from ..types import EnvParams, check_params
from .base import Step, Task, frame_of, near_agent

METRIC_KEYS = ("flight_time", "waypoint_reached", "intrusion_events", "intrusion_time",
               "sector_exit_events", "time_outside_sector", "restricted_area_events",
               "time_in_restricted_area")


def obs_spec(n_aircraft, n_obstacles, n_sector_points=N_SECTOR_POINTS):
    """Give ``{key: (low, high, size)}`` of the observation of one agent, as the reference."""
    unit, real = (-1.0, 1.0), (-np.inf, np.inf)
    n, a, s = n_aircraft - 1, n_obstacles, n_sector_points
    spec = {
        "cos_drift": (*unit, 1), "sin_drift": (*unit, 1),
        "waypoint_distance": (*real, 1), "airspeed": (*real, 1),
        "x_r": (*real, n), "y_r": (*real, n), "vx_r": (*real, n), "vy_r": (*real, n),
        "cos_track": (*unit, n), "sin_track": (*unit, n), "intruder_distance": (*real, n),
        "obstacle_distance": (*real, a), "obstacle_cos_bearing": (*unit, a),
        "obstacle_sin_bearing": (*unit, a), "obstacle_radius": (0.0, np.inf, a),
        "sector_point_distance": (*real, s), "sector_point_cos_bearing": (*unit, s),
        "sector_point_sin_bearing": (*unit, s),
        "inside_sector": (0.0, 1.0, 1),
    }
    assert tuple(spec) == OBS_KEYS
    return spec


@dataclass(frozen=True)
class CompetitionTask(Task):
    """The competition task. ``make_task`` gives it from the arguments of the reference environments."""

    kind: str = "ma"                       # "sa" or "ma"
    n_aircraft: int = 10                   # "ma": the agents. "sa": 1 agent + the intruder slots
    n_obstacles: int = 5                   # area slots, also in the observation
    agents: tuple = ("agent",)             # names of the agents
    params: EnvParams = EnvParams()
    obs_params: ObsParams = ObsParams()
    weights: RewardWeights = RewardWeights()
    mode: str = "competition"              # mode of the scenario generator
    center: tuple = (52.0, 4.0)            # (lat, lon) deg, centre of the generated sector

    action_spec = (-1.0, 1.0, (2,))        # heading change, speed change
    info_keys = METRIC_KEYS

    def __post_init__(self):
        if self.kind not in DECISIONS:
            raise ValueError(f"kind is {self.kind!r}. It must be 'ma' or 'sa'.")
        check_params(self.params)

    @property
    def n_slots(self):
        return self.n_aircraft

    @property
    def name(self):
        return f"competition_{self.kind}"

    @property
    def dt(self):
        return self.params.dt

    @property
    def action_frequency(self):
        return self.params.action_frequency

    @property
    def obs_spec(self):
        return obs_spec(self.n_aircraft, self.n_obstacles)

    def jit_key(self):
        # not in the key: the agent names, ``mode`` and ``center`` (only the generator and the
        # wrappers read them)
        return (type(self), self.kind, self.n_aircraft, self.n_obstacles, len(self.agents),
                self.params, self.obs_params, self.weights)

    @functools.cached_property
    def generator(self):
        """The scenario generator of this task object (``scenario_gen.make_generator``)."""
        from ..scenario_gen import make_generator
        sizes = (dict(n_intruders=self.n_aircraft - 1) if self.kind == "sa"
                 else dict(n_intruders=0, n_agents=self.n_aircraft))
        return make_generator(self.mode, n_obstacles=self.n_obstacles,
                              agent_speed=self.obs_params.spd_mean, center=self.center, **sizes)

    def to_arrays(self, scenario):
        """Give the scenario arrays (an ``EnvPool`` with no leading axis) of a ``scenario_gen.Scenario``."""
        sizes = dict(
            n_aircraft=self.n_aircraft, n_areas=self.n_obstacles,
            n_area_vertices=max([MAX_AREA_VERTICES] + [len(o.vertices) for o in scenario.obstacles]),
            n_sector_vertices=max(scenario_np.MAX_SECTOR_VERTICES, len(scenario.sector)))
        if self.kind == "sa":
            sizes["n_route_waypoints"] = max([scenario_np.MAX_ROUTE_WAYPOINTS]
                                             + [len(r.waypoints) - 1 for r in scenario.intruder_routes])
        return EnvPool(scenario_np.to_arrays(scenario, **sizes),
                       static_np(scenario, self.n_obstacles, N_SECTOR_POINTS))

    def generate(self, rng):
        return self.to_arrays(self.generator.generate(rng))

    def pool(self, scenarios):
        """Give the pool of a list of ``scenario_gen.Scenario``."""
        return batch_env.make_pool(scenarios, n_aircraft=self.n_aircraft, n_obstacles=self.n_obstacles)

    def make_pool(self, n_scenarios, rng):
        return self.pool([self.generator.generate(rng) for _ in range(n_scenarios)])

    def reset(self, scenario):
        arrays, static = scenario
        state = core.reset(arrays, self.params)
        obs = observe(state, arrays, static, self.obs_params, alive=arrays.ac_mask)
        return state, obs, self.info(state)

    def step(self, state, scenario, action):
        arrays, static = scenario
        final, obs, reward, done = DECISIONS[self.kind](
            state, arrays, static, action, self.params, self.obs_params, self.weights)
        if self.kind == "sa":
            # the reference reads the two flags from the counters of the agent
            terminated = final.metrics.waypoint_reached == 1
            truncated = final.metrics.flight_time >= self.params.time_limit
        else:
            terminated, truncated = done.terminated, done.truncated
        return final, Step(obs, reward, terminated, truncated, done.episode, self.info(final))

    def active(self, state):
        return state.alive

    # ---- pictures ----
    def frame(self, state, scenario):
        arrays, _ = scenario
        if self.kind == "ma":                   # the reference takes the colour from its intrusion counter
            return frame_of(state.ac, state.alive, jnp.any(state.in_intrusion, axis=1))
        real = jnp.asarray(arrays.ac_mask, bool)
        return frame_of(state.ac, real, near_agent(state.ac, self.params.intrusion_nm, real))

    def trace(self, state, scenario, action):
        arrays, _ = scenario

        def update(s, _):
            run = jnp.any(s.alive)
            s, _ = core.substep(s, arrays, self.params)
            return s, (self.frame(s, scenario), run)
        start = core.apply_action(state, arrays, action, self.params)
        return lax.scan(update, start, None, length=self.params.action_frequency)[1]

    def map(self, scenario, center=None):
        """center: (lat, lon) deg of the sector, for a scenario that has another centre than the task."""
        a = type(scenario.scenario)(*(np.asarray(v) for v in scenario.scenario))
        points = lambda lat, lon: np.stack([lat, lon], axis=-1)
        routes = [np.concatenate([points(a.start_lat[i:i + 1], a.start_lon[i:i + 1]),
                                  points(a.route_lat[i, :n], a.route_lon[i, :n])])
                  for i, n in enumerate(a.route_nwp.tolist()) if n]
        return {"center": np.array(self.center if center is None else center, float),
                "sector": a.sector[:int(a.sector_nvert)],
                "areas": [v[:n] for v, n in zip(a.areas, a.area_nvert.tolist()) if n],
                "routes": routes, "goals": points(a.goal_lat, a.goal_lon)[a.agent_mask & a.ac_mask],
                "intrusion_nm": float(self.params.intrusion_nm), "goal_km": float(self.params.goal_km)}

    @staticmethod
    def info(state):
        """Give the counters of each aircraft, ``{key: [N]}``."""
        return {name: getattr(state.metrics, name) for name in METRIC_KEYS}


def make_task(kind, n_aircraft, n_obstacles=5, mode="competition", agents=("agent",),
              d_heading=45.0, d_speed=20 / 3, action_frequency=10,
              reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
              restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
              episode_time_limit=3000.0, intrusion_distance=5.0, distance_margin=5.0,
              ac_spd=150.0, altitude=350.0, center=(52.0, 4.0)):
    """Give the ``CompetitionTask`` for the argument names of the reference environments."""
    if action_frequency < 1:
        raise ValueError("action_frequency must be 1 or more.")
    params = EnvParams(action_frequency=int(action_frequency), time_limit=episode_time_limit,
                       intrusion_nm=intrusion_distance, goal_km=distance_margin,
                       d_heading=d_heading, d_speed=d_speed, altitude=altitude)
    weights = RewardWeights(reach_reward, drift_penalty, intrusion_penalty,
                            restricted_area_penalty, sector_exit_penalty)
    return CompetitionTask(kind=kind, n_aircraft=int(n_aircraft), n_obstacles=int(n_obstacles),
                           agents=tuple(agents), params=params, obs_params=ObsParams(spd_mean=ac_spd),
                           weights=weights, mode=mode, center=tuple(center))
