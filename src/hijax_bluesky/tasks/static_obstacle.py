"""The task ``StaticObstacleEnv-v0`` of BlueSky Gym: fly to a waypoint between restricted areas.

Mirror of ``bluesky_gym/envs/static_obstacle_env.py`` of the reference repo. One
aircraft (A320, 350 m, CAS 150 m/s) starts at 52 N, 4 E with the heading to its
waypoint. Ten polygons are restricted areas. The action is a heading change and
a speed change. One decision is 10 updates of 1 s.

The port copies these properties of the reference:

- The episode ends (``terminated``) in the update in which the aircraft is
  inside an area, or in the first update of a decision that starts within
  5 km of the waypoint. A decision that ends has fewer than 10 updates.
- The reward of a decision is the reward of its last update only, not a sum.
- The waypoint distance and the drift of the reward are those of the last
  observation (the start of the decision), not those of the update.
- The reference returns ``truncated`` False. The registered environment has a
  limit of 100 decisions (Gymnasium ``TimeLimit``), which gives ``truncated``
  True at decision 100. This task has the same limit (``max_steps``).

Different to the reference: ``average_drift`` is a sum divided by a count. The
reference takes the NumPy mean of a list (another order of the additions).
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import geo, kinematics
from ..polygon import point_in_polygon
from . import gen, obs
from .base import Step, Task, frame_of, step_limit

DISTANCE_MARGIN = 5            # km
REACH_REWARD = 1
DRIFT_PENALTY = -0.01
RESTRICTED_AREA_INTRUSION_PENALTY = -5
WAYPOINT_DISTANCE_MIN = 100    # km
WAYPOINT_DISTANCE_MAX = 170    # km
OBSTACLE_DISTANCE_MIN = 20     # km
OBSTACLE_DISTANCE_MAX = 150    # km
D_HEADING = 45                 # deg
D_SPEED = 20/3                 # kts
AC_SPD = 150                   # m/s CAS
ALTITUDE = 350                 # m
NUM_OBSTACLES = 10
OBSTACLE_AREA_RANGE = (50, 1000)   # NM2
START = (52.0, 4.0)            # deg, the default position of a new aircraft in BlueSky
MAX_EPISODE_STEPS = 100        # the limit of the registered environment


class Scenario(NamedTuple):
    """One episode before its start."""
    wpt_lat: np.ndarray        # [1] deg
    wpt_lon: np.ndarray        # [1] deg
    obs_lat: np.ndarray        # [K] deg, centre of each area
    obs_lon: np.ndarray        # [K] deg
    obs_radius: np.ndarray     # [K] NM, radius of the circle of each area
    obs_vertices: np.ndarray   # [K, V, 2] (lat, lon) deg, padded
    obs_n: np.ndarray          # [K] int, vertices of each area


class State(NamedTuple):
    ac: kinematics.Aircraft    # [1]
    steps: jnp.ndarray         # [] int, decisions of the episode
    reached: jnp.ndarray       # [] bool, the waypoint is reached
    crashed: jnp.ndarray       # [] bool, the aircraft was inside an area
    drift_sum: jnp.ndarray     # [] rad, sum of the absolute drift of each update
    drift_n: jnp.ndarray       # [] int, updates in the sum
    done: jnp.ndarray          # [] bool, the episode ended


def keep(done, old, new):
    """Give ``old`` where the episode ended before this update, else ``new``."""
    return jax.tree.map(lambda o, n: jnp.where(done, o, n), old, new)


@dataclass(frozen=True)
class StaticObstacleTask(Task):
    """The task of ``StaticObstacleEnv-v0``."""

    action_frequency: int = 10             # updates per decision
    dt: float = 1.0                        # s, time of one update
    max_steps: int | None = MAX_EPISODE_STEPS     # decisions, then ``truncated``. None: no limit
    max_vertices: int = 24                 # vertex slots of one area (largest in 40,000 areas: 15)

    name = "static_obstacle"
    agents = ("KL001",)
    n_slots = 1
    action_spec = (-1.0, 1.0, (2,))        # heading change, speed change
    info_keys = ("waypoint_reached", "crashed", "average_drift")
    radius_norm = float(np.sqrt(OBSTACLE_AREA_RANGE[1] / np.pi))

    @property
    def obs_spec(self):
        unit, real, k = (-1.0, 1.0), (-np.inf, np.inf), NUM_OBSTACLES
        return {"cos_drift": (*unit, 1), "sin_drift": (*unit, 1), "waypoint_distance": (*real, 1),
                "obstacle_distance": (*real, k), "obstacle_cos_bearing": (*unit, k),
                "obstacle_sin_bearing": (*unit, k), "obstacle_radius": (0.0, np.inf, k)}

    def jit_key(self):
        return (type(self), self.action_frequency, self.dt, self.max_steps)

    # ---- scenario (NumPy) ----
    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        gen.new_aircraft(rs)
        lat0, lon0 = np.float64(START[0]), np.float64(START[1])
        centres = []
        for _ in range(NUM_OBSTACLES):
            dis = rs.randint(OBSTACLE_DISTANCE_MIN, OBSTACLE_DISTANCE_MAX)
            hdg = rs.randint(0, 360)
            centres.append(gen.get_point_at_distance(lat0, lon0, dis, hdg))
        polygons, radii = [], []
        for centre in centres:
            poly_area = rs.randint(OBSTACLE_AREA_RANGE[0]*2, OBSTACLE_AREA_RANGE[1])
            radius = np.sqrt(poly_area / np.pi)
            p, _ = gen.random_polygon(rs, radius, OBSTACLE_AREA_RANGE[0])
            polygons.append([gen.nm_to_latlong(centre, point) for point in p])
            radii.append(radius)
        for _ in range(1001):
            wpt_dis = rs.randint(WAYPOINT_DISTANCE_MIN, WAYPOINT_DISTANCE_MAX)
            wpt_hdg = rs.randint(0, 360)
            wpt_lat, wpt_lon = gen.get_point_at_distance(lat0, lon0, wpt_dis, wpt_hdg)
            if not any(gen.inside(wpt_lat, wpt_lon, p) for p in polygons):
                break
        else:
            raise RuntimeError("No waypoint outside the areas after 1001 draws.")
        return self.scenario(wpt_lat, wpt_lon, [c[0] for c in centres], [c[1] for c in centres],
                             radii, polygons)

    def scenario(self, wpt_lat, wpt_lon, obs_lat, obs_lon, obs_radius, polygons):
        """Give the scenario arrays. polygons: a list of ``[vertices, 2]`` (lat, lon) arrays."""
        vertices, n = gen.padded(polygons, self.max_vertices, "restricted area")
        f = lambda v: np.atleast_1d(np.asarray(v, dtype=float))
        return Scenario(f(wpt_lat), f(wpt_lon), f(obs_lat), f(obs_lon), f(obs_radius), vertices, n)

    # ---- episode (JAX) ----
    def reset(self, scenario):
        lat = jnp.asarray(scenario.wpt_lat)[:1] * 0 + START[0]
        lon = jnp.zeros_like(lat) + START[1]
        # the reference sets the heading and the selected track to the bearing of the waypoint
        qdr, _ = geo.kwikqdrdist_compiled(lat, lon, scenario.wpt_lat, scenario.wpt_lon)
        ac = kinematics.create(lat, lon, qdr, float(AC_SPD), float(ALTITUDE))
        zero = jnp.zeros((), lat.dtype)
        no = jnp.zeros((), bool)
        state = State(ac, jnp.zeros((), jnp.int32), no, no, zero, jnp.zeros((), jnp.int32), no)
        return state, self.observe(state, scenario), self.info(state)

    def command(self, ac, action):
        """Give the aircraft with the selected track and speed of an action ``[N, 2]``."""
        a = jnp.asarray(action, ac.lat.dtype)
        return ac._replace(ap_trk=kinematics.heading_command(ac.hdg, a[:, 0], D_HEADING),
                           selspd=kinematics.speed_command(ac.cas, a[:, 1], D_SPEED))

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep(ac, self.dt, float(ALTITUDE))

    def areas_inside(self, ac, scenario):
        """Give the number of areas that hold the aircraft."""
        inside = jax.vmap(lambda v, n: point_in_polygon(ac.lat[0], ac.lon[0], v, n))(
            jnp.asarray(scenario.obs_vertices), jnp.asarray(scenario.obs_n))
        return jnp.sum(inside)

    def step(self, state, scenario, action):
        # the values of the last observation: the reward of each update uses them
        drift_deg, dist_km = obs.drift(state.ac.lat[0], state.ac.lon[0], state.ac.hdg[0],
                                       scenario.wpt_lat[0], scenario.wpt_lon[0])
        drift = jnp.abs(jnp.deg2rad(drift_deg))
        ac = self.command(state.ac, action)
        reached, crashed, done = state.reached, state.crashed, state.done
        drift_sum, drift_n = state.drift_sum, state.drift_n
        reward = jnp.zeros((), ac.lat.dtype)
        for _ in range(self.action_frequency):
            run = ~done
            ac = keep(done, ac, self.fly(ac)[0])
            reach_now = run & (dist_km < DISTANCE_MARGIN) & ~reached
            reached = reached | reach_now
            n_inside = jnp.where(run, self.areas_inside(ac, scenario), 0)
            crashed = crashed | (n_inside > 0)
            update_reward = (reach_now * REACH_REWARD + drift * DRIFT_PENALTY
                             + n_inside * RESTRICTED_AREA_INTRUSION_PENALTY)
            reward = jnp.where(run, update_reward, reward)
            drift_sum = drift_sum + jnp.where(run, drift, 0.0)
            drift_n = drift_n + run
            done = done | reached | (n_inside > 0)
        steps = state.steps + 1
        truncated = step_limit(steps, self.max_steps)
        new = State(ac, steps, reached, crashed, drift_sum, drift_n, done | truncated)
        one = lambda v: jnp.reshape(v, (1,))
        return new, Step(self.observe(new, scenario), one(reward), one(done), one(truncated),
                         done | truncated, self.info(new))

    def active(self, state):
        return jnp.reshape(~state.done, (1,))

    def observe(self, state, scenario):
        ac = state.ac
        lat, lon, hdg = ac.lat[0], ac.lon[0], ac.hdg[0]
        out = {**obs.waypoint_obs(lat, lon, hdg, scenario.wpt_lat, scenario.wpt_lon, 1,
                                  float(WAYPOINT_DISTANCE_MAX)),
               **obs.obstacle_obs(lat, lon, hdg, scenario.obs_lat, scenario.obs_lon,
                                  scenario.obs_radius, NUM_OBSTACLES, float(WAYPOINT_DISTANCE_MAX),
                                  self.radius_norm)}
        return obs.rows(out, 1)

    # ---- pictures ----
    def frame(self, state, scenario):
        return frame_of(state.ac, jnp.ones(1, bool), jnp.zeros(1, bool), jnp.reshape(state.reached, (1,)))

    def trace(self, state, scenario, action):
        _, dist_km = obs.drift(state.ac.lat[0], state.ac.lon[0], state.ac.hdg[0],
                               scenario.wpt_lat[0], scenario.wpt_lon[0])
        ac, reached, done = self.command(state.ac, action), state.reached, state.done
        frames, flown = [], []
        for _ in range(self.action_frequency):
            run = ~done
            ac = keep(done, ac, self.fly(ac)[0])
            reached = reached | (run & (dist_km < DISTANCE_MARGIN))
            done = done | reached | (run & (self.areas_inside(ac, scenario) > 0))
            frames.append(self.frame(state._replace(ac=ac, reached=reached), scenario))
            flown.append(run)
        return jax.tree.map(lambda *v: jnp.stack(v), *frames), jnp.stack(flown)

    def map(self, scenario):
        corners = zip(np.asarray(scenario.obs_vertices), np.asarray(scenario.obs_n).tolist())
        return {"waypoints": np.stack([scenario.wpt_lat, scenario.wpt_lon], axis=1),
                "areas": [np.array(v[:n]) for v, n in corners]}

    def info(self, state):
        one = lambda v: jnp.reshape(v, (1,))
        return {"waypoint_reached": one(state.reached.astype(jnp.int32)),
                "crashed": one(state.crashed.astype(jnp.int32)),
                "average_drift": one(state.drift_sum / state.drift_n)}
