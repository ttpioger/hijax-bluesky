"""The tasks of sector conflict resolution of BlueSky Gym: single agent and multi agent.

- ``SectorCRTask``: mirror of ``bluesky_gym/envs/sector_cr_env.py``
  (``SectorCREnv-v0``). Aircraft 0 is the agent. The other aircraft fly
  straight. The observation is a dict.
- ``SectorCRZooTask``: mirror of ``bluesky_zoo/sector_cr/sector_cr.py``
  (PettingZoo). Each aircraft is an agent. The observation is one flat array.

All aircraft are A320 at 350 m with CAS 150 m/s. They start inside a random
polygon (the sector) with the heading to a waypoint on its border. The action is
a heading change and a speed change. One decision is 5 updates of 1 s. No
aircraft is removed.

Properties of the reference that the port copies:

- Single agent: the episode never gives ``terminated``. It gives ``truncated``
  when the agent is outside the sector at the end of a decision. The registered
  environment has a limit of 200 decisions (``max_steps``).
- Multi agent: ``truncated`` is True for all agents when all agents are outside
  the sector; else it is False for all. There is no other end. The info is the
  same for each agent: the sums over all agents. The waypoints are 10 times
  farther from the centre than the border. The speed action adds
  ``action * 20/3`` m/s to the CAS (the single-agent environment adds
  ``action * 20/3`` kts). The intrusion distance is 5.5 NM (single agent: 5 NM).

Different to the reference:

- Single agent: the reference draws the number of aircraft from a normal
  distribution with no upper limit. This task has ``max_aircraft`` rows;
  ``generate`` raises ``ValueError`` for a scenario with more aircraft.
- ``average_drift`` is a sum divided by a count (the reference: NumPy mean).
- Multi agent: ``max_steps`` (default None: no limit) can end an episode.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import geo, kinematics
from ..constants import KTS, MPS2KT, NM2KM
from ..polygon import point_in_polygon
from . import gen, obs
from .base import Step, Task, frame_of, near_agent, step_limit, trace_copies

AC_DENSITY_RANGE = (0.003, 0.007)   # aircraft per NM2
AC_DENSITY_MU = 0.003
AC_DENSITY_SIGMA = 0.001
POLY_AREA_RANGE = (2400, 3750)      # NM2
CENTER = np.array([51.990426702297746, 4.376124857109851])
ALTITUDE = 350                      # m
AC_SPD = 150                        # m/s CAS
ACTION_FREQUENCY = 5
DRIFT_PENALTY = -0.1
INTRUSION_PENALTY = -1
D_HEADING = 22.5                    # deg
D_VELOCITY = 20/3
NUM_AC_STATE = 4                    # intruders in the single-agent observation
INTRUSION_DISTANCE = 5              # NM, single agent
ZOO_NUM_AC_STATE = 3                # intruders in the multi-agent observation
ZOO_INTRUSION_DISTANCE = 5.5        # NM, multi agent
MAX_EPISODE_STEPS = 200             # the limit of the registered single-agent environment


class Scenario(NamedTuple):
    """One episode before its start."""
    poly: np.ndarray      # [V, 2] (lat, lon) deg, the sector, padded
    poly_n: np.ndarray    # [] int, vertices of the sector
    lat: np.ndarray       # [N] deg, start position
    lon: np.ndarray       # [N] deg
    hdg: np.ndarray       # [N] deg, start heading
    wpt_lat: np.ndarray   # [N] deg, waypoint of each aircraft
    wpt_lon: np.ndarray   # [N] deg
    n_ac: np.ndarray      # [] int, real aircraft. The rows from ``n_ac`` on are padding


class State(NamedTuple):
    ac: kinematics.Aircraft
    steps: jnp.ndarray              # [] int, decisions of the episode
    total_reward: jnp.ndarray       # [] sum of the rewards of all agents (multi agent)
    total_intrusions: jnp.ndarray   # [] int
    drift_sum: jnp.ndarray          # [] rad
    drift_n: jnp.ndarray            # [] int
    done: jnp.ndarray               # [] bool


def sector_polygon(rs):
    """Give the sector: vertices [NM] around ``CENTER`` and the area [NM2]."""
    return gen.random_polygon(rs, np.sqrt(POLY_AREA_RANGE[1] / np.pi), POLY_AREA_RANGE[0])


def border_waypoints(rs, poly_points, num_ac, scale=1):
    """Give one point [NM] per aircraft on the border of the sector. Mirror of ``_generate_waypoints``."""
    edges = []
    perim_tot = 0
    for i in range(len(poly_points)):
        p1 = np.array(poly_points[i])
        p2 = np.array(poly_points[(i+1) % len(poly_points)])
        len_edge = gen.euclidean_distance(p1, p2)
        edges.append((p1, p2, len_edge))
        perim_tot += len_edge
    d_list = [rs.uniform(0, perim_tot) for _ in range(num_ac)]
    d_list.sort()
    wpts = []
    current_d = 0
    for d in d_list:
        while d > current_d + edges[0][2]:
            current_d += edges[0][2]
            edges.pop(0)
        edge = edges[0]
        frac = (d - current_d) / edge[2]
        p = edge[0] + frac * (edge[1] - edge[0])
        if scale != 1:
            p = p*scale
        wpts.append(p)
    return wpts


def start_positions(rs, poly_points, poly_latlon, num_ac):
    """Give ``num_ac`` random points (lat, lon) inside the sector. Mirror of ``_generate_ac``."""
    min_x = min(poly_points[:, 0])
    min_y = min(poly_points[:, 1])
    max_x = max(poly_points[:, 0])
    max_y = max(poly_points[:, 1])
    out = []
    while len(out) < num_ac:
        p = np.array([rs.uniform(min_x, max_x), rs.uniform(min_y, max_y)])
        p = gen.nm_to_latlong(CENTER, p)
        if gen.inside(p[0], p[1], poly_latlon):
            out.append(p)
    return out


def scenario_arrays(poly_points, wpts, positions, n_slots, max_vertices):
    """Give the ``Scenario`` from the sector [NM], the waypoints [NM] and the start positions (lat, lon)."""
    n_ac = len(positions)
    if n_ac > n_slots:
        raise ValueError(f"The scenario has {n_ac} aircraft. The maximum is {n_slots}.")
    poly_latlon = [gen.nm_to_latlong(CENTER, point) for point in poly_points]
    poly, poly_n = gen.padded([poly_latlon], max_vertices, "sector")
    wpt = [gen.nm_to_latlong(CENTER, w) for w in wpts]
    hdg = [gen.get_hdg(positions[i], wpt[i]) for i in range(n_ac)]

    def pad(values):
        values = np.asarray(values, dtype=float)
        return np.concatenate([values, np.repeat(values[:1], n_slots - n_ac)])
    return Scenario(poly[0], poly_n[0], pad([p[0] for p in positions]), pad([p[1] for p in positions]),
                    pad(hdg), pad([w[0] for w in wpt]), pad([w[1] for w in wpt]),
                    np.asarray(n_ac, np.int32))


def _reset(scenario):
    ac = kinematics.create(jnp.asarray(scenario.lat), scenario.lon, scenario.hdg, float(AC_SPD),
                           float(ALTITUDE))
    zero, count = jnp.zeros((), ac.lat.dtype), jnp.zeros((), jnp.int32)
    return State(ac, count, zero, count, zero, count, jnp.zeros((), bool))


def _info(state, n):
    full = lambda v: jnp.broadcast_to(v, (n,))
    return {"total_intrusions": full(state.total_intrusions),
            "average_drift": full(state.drift_sum / state.drift_n)}


@dataclass(frozen=True)
class SectorCRTask(Task):
    """The task of ``SectorCREnv-v0`` (single agent)."""

    ac_density_mode: str = "normal"        # "normal" or another value (uniform), as the reference
    max_aircraft: int = 32                 # aircraft rows (27 at the largest density of the uniform mode)
    max_vertices: int = 32                 # vertex slots of the sector (largest in 20,000 sectors: 26)
    max_steps: int | None = MAX_EPISODE_STEPS     # decisions, then ``truncated``. None: no limit
    dt: float = 1.0                        # s, time of one update

    name = "sector_cr"
    action_frequency = ACTION_FREQUENCY
    agents = ("KL001",)
    action_spec = (-1.0, 1.0, (2,))        # heading change, speed change
    info_keys = ("total_intrusions", "average_drift")

    @property
    def n_slots(self):
        return self.max_aircraft

    @property
    def obs_spec(self):
        unit, real, n = (-1.0, 1.0), (-np.inf, np.inf), NUM_AC_STATE
        return {"cos_drift": (*unit, 1), "sin_drift": (*unit, 1), "airspeed": (*real, 1),
                "x_r": (*real, n), "y_r": (*real, n), "vx_r": (*real, n), "vy_r": (*real, n),
                "cos_track": (*unit, n), "sin_track": (*unit, n), "intruder_distance": (*real, n)}

    def jit_key(self):
        return (type(self), self.max_aircraft, self.max_steps, self.dt)

    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        p, area = sector_polygon(rs)
        poly_points = np.array(p)
        if self.ac_density_mode == "normal":
            rand_density = rs.normal(AC_DENSITY_MU, AC_DENSITY_SIGMA)
        else:
            rand_density = rs.uniform(*AC_DENSITY_RANGE)
        num_ac = int(max(np.ceil(rand_density * area), NUM_AC_STATE+1))
        wpts = border_waypoints(rs, poly_points, num_ac)
        poly_latlon = [gen.nm_to_latlong(CENTER, point) for point in p]
        positions = start_positions(rs, poly_points, poly_latlon, num_ac)
        gen.new_aircraft(rs, 1)
        for _ in range(num_ac - 1):
            gen.new_aircraft(rs, 1)
        return scenario_arrays(poly_points, wpts, positions, self.max_aircraft, self.max_vertices)

    def reset(self, scenario):
        state = _reset(scenario)
        return state, self.observe(state, scenario), _info(state, self.n_slots)

    def command(self, ac, action):
        """Give the aircraft with the selected track and speed of the agent (row 0 of ``action``)."""
        a = jnp.asarray(action, ac.lat.dtype)
        agent = jnp.arange(ac.lat.shape[0]) == 0
        return ac._replace(
            ap_trk=jnp.where(agent, kinematics.heading_command(ac.hdg, a[:, 0], D_HEADING), ac.ap_trk),
            selspd=jnp.where(agent, kinematics.speed_command(ac.cas, a[:, 1], D_VELOCITY), ac.selspd))

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep(ac, self.dt, float(ALTITUDE))

    def step(self, state, scenario, action):
        ac = self.command(state.ac, action)
        for _ in range(ACTION_FREQUENCY):
            ac, _ = self.fly(ac)
        n = self.n_slots
        drift_deg, _ = obs.drift(ac.lat[0], ac.lon[0], ac.hdg[0], scenario.wpt_lat[0], scenario.wpt_lon[0])
        drift = jnp.abs(jnp.deg2rad(drift_deg))
        _, dist = geo.kwikqdrdist_compiled(ac.lat[0], ac.lon[0], ac.lat, ac.lon)
        others = (jnp.arange(n) < scenario.n_ac) & (jnp.arange(n) != 0)
        intrusions = jnp.sum(others & (dist < INTRUSION_DISTANCE))
        reward = drift * DRIFT_PENALTY + intrusions * INTRUSION_PENALTY
        outside = ~point_in_polygon(ac.lat[0], ac.lon[0], scenario.poly, scenario.poly_n)
        steps = state.steps + 1
        truncated = outside | step_limit(steps, self.max_steps)
        new = State(ac, steps, state.total_reward + reward, state.total_intrusions + intrusions,
                    state.drift_sum + drift, state.drift_n + 1, truncated)
        full = lambda v: jnp.broadcast_to(v, (n,))
        return new, Step(self.observe(new, scenario), full(reward), full(jnp.zeros((), bool)),
                         full(truncated), truncated, _info(new, n))

    def active(self, state):
        return (jnp.arange(self.n_slots) == 0) & ~state.done

    def observe(self, state, scenario):
        ac = state.ac
        valid = jnp.arange(self.n_slots) < scenario.n_ac
        out = {**obs.drift_obs(ac.lat[0], ac.lon[0], ac.hdg[0], scenario.wpt_lat[0], scenario.wpt_lon[0]),
               **obs.airspeed_obs(ac.tas[0], float(AC_SPD), 6.0),
               **obs.intruder_obs(0, ac.lat, ac.lon, ac.hdg, ac.tas, valid, NUM_AC_STATE)}
        return obs.rows(out, self.n_slots)

    # ---- pictures ----
    def frame(self, state, scenario):
        real = jnp.arange(self.n_slots) < scenario.n_ac
        return frame_of(state.ac, real, near_agent(state.ac, INTRUSION_DISTANCE, real))

    def trace(self, state, scenario, action):
        return trace_copies(self, state, scenario, action, ACTION_FREQUENCY)

    def map(self, scenario):
        return {"sector": np.array(scenario.poly[:int(scenario.poly_n)])}


@dataclass(frozen=True)
class SectorCRZooTask(Task):
    """The task of the PettingZoo environment ``sector_cr`` (multi agent)."""

    n_agents: int = 10
    max_vertices: int = 32                 # vertex slots of the sector
    max_steps: int | None = None           # decisions, then ``truncated``. None: no limit (the reference)
    dt: float = 1.0                        # s, time of one update

    name = "sector_cr_ma"
    action_frequency = ACTION_FREQUENCY
    action_spec = (-1.0, 1.0, (2,))        # heading change, speed change
    info_keys = ("total_reward", "total_intrusions", "average_drift")
    flat_obs = True                        # the observation of an agent is one array, not a dict

    def __post_init__(self):
        if self.n_agents <= ZOO_NUM_AC_STATE:
            raise ValueError(f"n_agents is {self.n_agents}. The observation needs "
                             f"{ZOO_NUM_AC_STATE} other aircraft, thus {ZOO_NUM_AC_STATE + 1} agents or more.")

    @property
    def agents(self):
        return tuple(f'kl00{i+1}'.upper() for i in range(self.n_agents))

    @property
    def n_slots(self):
        return self.n_agents

    @property
    def obs_spec(self):
        return {"obs": (-np.inf, np.inf, 3 + 7*ZOO_NUM_AC_STATE)}

    def jit_key(self):
        return (type(self), self.n_agents, self.max_steps, self.dt)

    def streams(self, seed=None):
        return gen.streams(seed)

    def generate(self, rng):
        """Give one scenario. rng: a seed, a ``RandomState`` or a ``Generator`` (``gen.legacy``)."""
        rs = gen.legacy(rng)
        p, _ = sector_polygon(rs)
        poly_points = np.array(p)
        wpts = border_waypoints(rs, poly_points, self.n_agents, scale=10)
        poly_latlon = [gen.nm_to_latlong(CENTER, point) for point in p]
        positions = start_positions(rs, poly_points, poly_latlon, self.n_agents)
        for _ in range(self.n_agents):
            gen.new_aircraft(rs, 1)
        return scenario_arrays(poly_points, wpts, positions, self.n_agents, self.max_vertices)

    def reset(self, scenario):
        state = _reset(scenario)
        return state, self.observe(state, scenario), self.info(state)

    def command(self, ac, action):
        """Give the aircraft with the selected track and speed of the actions ``[N, 2]``."""
        a = jnp.asarray(action, ac.lat.dtype)
        heading_new = obs.bound_angle_branches(ac.hdg + a[:, 0] * D_HEADING)
        speed_new = (ac.cas + a[:, 1] * D_VELOCITY) * MPS2KT       # the text value of the command, kts
        return ac._replace(ap_trk=heading_new, selspd=speed_new * KTS)

    def fly(self, ac):
        """Fly one update. Give ``aircraft, values of the update``."""
        return kinematics.substep(ac, self.dt, float(ALTITUDE))

    def step(self, state, scenario, action):
        ac = self.command(state.ac, action)
        for _ in range(ACTION_FREQUENCY):
            ac, _ = self.fly(ac)
        n = self.n_agents
        qdr, _ = geo.kwikqdrdist_compiled(ac.lat, ac.lon, scenario.wpt_lat, scenario.wpt_lon)
        drift = jnp.abs(jnp.deg2rad(obs.bound_angle_branches(ac.hdg - qdr)))
        _, dist = geo.kwikqdrdist_compiled(ac.lat[:, None], ac.lon[:, None], ac.lat[None, :], ac.lon[None, :])
        intrusions = jnp.sum(~jnp.eye(n, dtype=bool) & (dist < ZOO_INTRUSION_DISTANCE), axis=1)
        reward = drift * DRIFT_PENALTY + intrusions * INTRUSION_PENALTY
        total_reward, drift_sum = state.total_reward, state.drift_sum
        for i in range(n):                      # the order of the additions of the reference
            total_reward = total_reward + reward[i]
            drift_sum = drift_sum + drift[i]
        inside = point_in_polygon(ac.lat, ac.lon, scenario.poly, scenario.poly_n)
        steps = state.steps + 1
        truncated = ~jnp.any(inside)
        if self.max_steps is not None:
            truncated = truncated | (steps >= self.max_steps)
        new = State(ac, steps, total_reward, state.total_intrusions + jnp.sum(intrusions), drift_sum,
                    state.drift_n + n, truncated)
        full = lambda v: jnp.broadcast_to(v, (n,))
        return new, Step(self.observe(new, scenario), reward, full(jnp.zeros((), bool)),
                         full(truncated), truncated, self.info(new))

    def active(self, state):
        return jnp.broadcast_to(~state.done, (self.n_agents,))

    # ---- pictures ----
    def frame(self, state, scenario):
        ac = state.ac
        _, dist = geo.kwikqdrdist(ac.lat[:, None], ac.lon[:, None], ac.lat[None, :], ac.lon[None, :])
        near = jnp.any(~jnp.eye(self.n_agents, dtype=bool) & (dist < ZOO_INTRUSION_DISTANCE), axis=1)
        return frame_of(ac, self.active(state), near)

    def trace(self, state, scenario, action):
        return trace_copies(self, state, scenario, action, ACTION_FREQUENCY)

    def map(self, scenario):
        return {"sector": np.array(scenario.poly[:int(scenario.poly_n)])}

    def info(self, state):
        return {"total_reward": jnp.broadcast_to(state.total_reward, (self.n_agents,)),
                **_info(state, self.n_agents)}

    def observe(self, state, scenario):
        """Give ``{"obs": [N, 24]}``. Mirror of ``SectorCR._get_observation``."""
        ac = state.ac
        n, k = self.n_agents, ZOO_NUM_AC_STATE
        qdr, _ = geo.kwikqdrdist_compiled(ac.lat, ac.lon, scenario.wpt_lat, scenario.wpt_lon)
        drift = jnp.deg2rad(obs.bound_angle_branches(ac.hdg - qdr))
        hdg = jnp.deg2rad(ac.hdg)
        vx = jnp.cos(hdg) * ac.tas                   # the ground speed is the true airspeed (no wind)
        vy = jnp.sin(hdg) * ac.tas
        # flat frame around the centre, in m: x = north, y = east
        x = (ac.lat - CENTER[0]) * 60 * NM2KM * 1000
        y = (ac.lon - CENTER[1]) * 60 * np.cos(np.radians(CENTER[0])) * NM2KM * 1000
        dx = x[None, :] - x[:, None]                 # [own, other]
        dy = y[None, :] - y[:, None]
        dist = jnp.sqrt(dx**2 + dy**2)
        order = jnp.argsort(jnp.where(jnp.eye(n, dtype=bool), jnp.inf, dist), axis=1)[:, :k]
        pick = lambda v: jnp.take_along_axis(v, order, axis=1)
        vx_r = vx[None, :] - vx[:, None]
        vy_r = vy[None, :] - vy[:, None]
        track = jnp.arctan2(vy_r, vx_r)
        flat = jnp.concatenate([
            jnp.cos(drift)[:, None], jnp.sin(drift)[:, None], ((ac.tas - 150) / 6)[:, None],
            pick(dx) / 13000, pick(dy) / 13000, pick(vx_r) / 32, pick(vy_r) / 66,
            pick(jnp.cos(track)), pick(jnp.sin(track)), (pick(dist) - 50000.) / 15000.], axis=1)
        return {"obs": flat}
