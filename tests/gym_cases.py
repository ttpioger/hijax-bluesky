"""The recorded BlueSky Gym episodes and the task of each one.

``Case(name)`` gives the task, the record and two scenarios:

- ``scenario``: the scenario that the record holds. The flight and decision tests start from it,
  so they do not depend on the last bits of the generator (user decision 2026-12-27, D39: on a CPU
  with AVX-512 the generator differs by 1 ulp from the records of the laptop).
- ``generated``: the scenario of the generator with the seed of the record. Only
  ``scenario_differences`` uses it.
"""

import numpy as np

import gym_replay as replay
from hijax_bluesky.tasks import horizontal_cr, merge, plan_waypoint, sector_cr, static_obstacle, vertical
from hijax_bluesky.tasks.horizontal_cr import HorizontalCRTask
from hijax_bluesky.tasks.merge import MergeTask
from hijax_bluesky.tasks.plan_waypoint import PlanWaypointTask
from hijax_bluesky.tasks.static_obstacle import StaticObstacleTask

ENVS = ("plan_waypoint", "static_obstacle", "sector_cr_ma", "sector_cr", "horizontal_cr")
# The P3 baseline is immutable. Merge has its own ten-record manifest, so a
# new file cannot silently change the old 36-episode comparison.
OLD_GYM_EPISODES = (
    "horizontal_cr_seed0_random", "horizontal_cr_seed0_zero",
    "horizontal_cr_seed1_random", "horizontal_cr_seed1_zero",
    "horizontal_cr_seed2_random", "horizontal_cr_seed2_zero",
    "plan_waypoint_seed0_goal", "plan_waypoint_seed0_random", "plan_waypoint_seed0_zero",
    "plan_waypoint_seed1_goal", "plan_waypoint_seed1_random", "plan_waypoint_seed1_zero",
    "plan_waypoint_seed2_goal", "plan_waypoint_seed2_random", "plan_waypoint_seed2_zero",
    "sector_cr_ma_seed0_random", "sector_cr_ma_seed0_zero",
    "sector_cr_ma_seed1_random", "sector_cr_ma_seed1_zero",
    "sector_cr_ma_seed2_random", "sector_cr_ma_seed2_zero",
    "sector_cr_seed0_random", "sector_cr_seed0_turn", "sector_cr_seed0_zero",
    "sector_cr_seed1_random", "sector_cr_seed1_zero",
    "sector_cr_seed2_random", "sector_cr_seed2_zero",
    "static_obstacle_seed0_random", "static_obstacle_seed0_zero",
    "static_obstacle_seed1_random", "static_obstacle_seed1_zero",
    "static_obstacle_seed2_random", "static_obstacle_seed2_zero",
    "static_obstacle_seed5_zero", "static_obstacle_seed7_zero",
)
MERGE_EPISODES = (
    "merge_seed0_zero", "merge_seed1_zero", "merge_seed2_zero", "merge_seed3_zero",
    "merge_seed0_random", "merge_seed1_random",
    "merge_seed0_runway", "merge_seed1_runway", "merge_seed2_runway", "merge_seed0_slow",
)
# The tasks with vertical motion (plan step P5b), 12 episodes per task, and one episode with an intruder at
# heading -90.00000000000001 deg, where the cosine of JAX and of NumPy differs by 1 ulp (D58).
VERTICAL_ENVS = ("descent", "vertical_cr")
VERTICAL_POLICIES = ("seed0_zero", "seed1_zero", "seed5724_zero", "seed0_random", "seed1_random", "seed2_random",
                     "seed0_down", "seed0_up", "seed0_land", "seed1_land", "seed2_land", "seed0_double")
VERTICAL_EPISODES = (*(f"{env}_{episode}" for env in VERTICAL_ENVS for episode in VERTICAL_POLICIES),
                     "vertical_cr_seed1021_down")
FILES = OLD_GYM_EPISODES
MERGE_FILES = MERGE_EPISODES
VERTICAL_FILES = VERTICAL_EPISODES


def env_of(name):
    if name.startswith("merge_seed"):
        return "merge"
    return next(env for env in ENVS + VERTICAL_ENVS if name.startswith(env + "_seed"))


def recorded_scenario(env, d):
    """Give the task and the scenario that a record holds.

    d: the record. Row 0 of ``lat``, ``lon``, ``hdg``, ``cas``, ``alt`` and ``vs`` is the state after the
    reset, and ``env_*`` are the attributes of the reference environment.
    """
    n = d["lat"].shape[1]                                # aircraft of the record
    start = [(d["lat"][0, i], d["lon"][0, i]) for i in range(n)]
    if env == "merge":
        task = MergeTask()
        return task, task.scenario(
            d["lat"][0], d["lon"][0], d["hdg"][0], d["cas"][0],
            wpt_lat=d["env_wpt_lat"], wpt_lon=d["env_wpt_lon"],
            rwy_lat=d["env_rwy_lat"], rwy_lon=d["env_rwy_lon"])
    if env in VERTICAL_ENVS:
        task = {"descent": vertical.DescentTask, "vertical_cr": vertical.VerticalCRTask}[env]()
        return task, vertical.Scenario(
            *(np.array(d[f][0], dtype=float) for f in ("lat", "lon", "hdg", "cas", "alt", "vs")),
            np.array([d["env_target_alt"]], dtype=float))
    if env == "plan_waypoint":
        task = PlanWaypointTask()
        return task, task.scenario(d["env_wpt_lat"], d["env_wpt_lon"])
    if env == "static_obstacle":
        task = StaticObstacleTask()
        k = d["env_obstacle_vertices_n"].astype(int)
        return task, task.scenario(
            d["env_wpt_lat"], d["env_wpt_lon"], d["env_obstacle_centre_lat"],
            d["env_obstacle_centre_lon"], d["env_obstacle_radius"],
            [d["env_obstacle_vertices"][i, :k[i]] for i in range(len(k))])
    if env == "horizontal_cr":
        # the record has no scenario arrays of the intruders: their start state is row 0
        return HorizontalCRTask(), horizontal_cr.Scenario(*(np.asarray(v, dtype=float) for v in (
            d["lat"][0], d["lon"][0], d["hdg"][0], d["cas"][0], d["env_wpt_lat"], d["env_wpt_lon"])))
    if env == "sector_cr":
        task = sector_cr.SectorCRTask()
        return task, sector_cr.scenario_arrays(d["env_poly_points"], d["env_wpts"], start,
                                               task.max_aircraft, task.max_vertices)
    task = sector_cr.SectorCRZooTask(n_agents=n)
    return task, sector_cr.scenario_arrays(d["env_poly_points"], d["env_wpts"], start, n, task.max_vertices)


class Case:
    def __init__(self, name):
        self.name, self.env = name, env_of(name)
        self.d, self.meta = replay.load(name)
        self.n = self.d["lat"].shape[1]                  # aircraft of the record
        self.task, self.scenario = recorded_scenario(self.env, self.d)
        self.generated = self.task.generate(self.meta["seed"])
        self.multi = self.env == "sector_cr_ma"

    def action_rows(self):
        if self.multi:
            return lambda k: np.asarray(self.d["actions"][k], dtype=float)
        return replay.agent_actions(self.d, self.task.n_slots)

    def scenario_differences(self):
        """Give the largest difference per scenario array: the generator against the record."""
        return {f: replay.worst(getattr(self.generated, f), rec)
                for f, rec in self.scenario._asdict().items()}

    def drift(self):
        """Give the ``DriftSums`` of the episode: the recorded distance to the waypoint per observation.

        None for the tasks with vertical motion: they have no waypoint.
        """
        d = self.d
        if self.env in VERTICAL_ENVS:
            return None
        if self.env == "merge":
            # waypoint_distance is d_NM / 250; DriftSums weighs in metres.
            return replay.DriftSums(d["obs_waypoint_distance"] * (250 * merge.NM2KM * 1000.0), 1)
        if self.env.startswith("sector_cr"):                 # no distance in the observation: from the state
            rows = np.r_[0, np.asarray(d["decision_end_update"], dtype=int)]
            agents = self.n if self.multi else 1
            wpt_lat, wpt_lon = (np.asarray(v)[:agents] for v in (self.scenario.wpt_lat, self.scenario.wpt_lon))
            return replay.DriftSums(replay.distance_m(d["lat"][rows, :agents], d["lon"][rows, :agents],
                                                      wpt_lat, wpt_lon), 1)
        module, reward_at = {"plan_waypoint": (plan_waypoint, None), "static_obstacle": (static_obstacle, 0),
                             "horizontal_cr": (horizontal_cr, 1)}[self.env]
        return replay.DriftSums(d["obs_waypoint_distance"] * (module.WAYPOINT_DISTANCE_MAX * 1000.0), reward_at)

    def flight(self, compiled, max_updates=None):
        if self.env == "merge":
            return replay.flight_merge(self.task, self.scenario, self.d, self.n, self.action_rows(),
                                       compiled=compiled, max_updates=max_updates)
        if self.env in VERTICAL_ENVS:
            return replay.flight_vertical(self.task, self.scenario, self.d, self.n, self.action_rows(),
                                          compiled=compiled, max_updates=max_updates)
        return replay.flight(self.task, self.scenario, self.d, self.n, self.action_rows(),
                             compiled=compiled, max_updates=max_updates)

    def steps(self, compiled=True):
        if self.multi:
            return replay.decisions_zoo(self.task, self.scenario, self.d, compiled=compiled, drift=self.drift())
        return replay.decisions(self.task, self.scenario, self.d, self.action_rows(), compiled=compiled,
                                state_rows=self.n, drift=self.drift())


def measure(name, eager_updates=None, eager_steps=False):
    c = Case(name)
    out = {"env": c.env, "scenario": c.scenario_differences(),
           "flight_eager": c.flight(False, eager_updates), "flight_jit": c.flight(True),
           "steps_jit": c.steps()}
    if eager_steps:
        out["steps_eager"] = c.steps(compiled=False)
    return out
