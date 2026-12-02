"""Replay of a recorded MA episode in the JAX simulator. Used by test 3."""

import json
from functools import partial

import jax
import numpy as np

from hijax_bluesky import env, scenario_np
from hijax_bluesky.extras.base_reward import RewardWeights, base_reward
from hijax_bluesky.scenario_gen import AgentSpec, Obstacle, Route, Scenario
from hijax_bluesky.types import EnvParams

STATE = ["lat", "lon", "hdg", "tas", "cas", "ax", "selspd", "ap_trk", "distflown"]
AUX = {
    "fuelflow": lambda a: a.perf.fuelflow,
    "axmax": lambda a: a.perf.axmax,
    "ap_tas": lambda a: a.ap_tas,
    "tgt_hdg": lambda a: a.tgt_hdg,
    "tgt_tas": lambda a: a.tgt_tas,
}
COPIES = {"gs": "tas", "trk": "hdg"}
# golden metric column -> field of ``Metrics`` (column 0 is the total reward)
METRIC_FIELDS = ["flight_time", "waypoint_reached", "intrusion_events", "intrusion_time",
                 "sector_exit_events", "time_outside_sector", "restricted_area_events",
                 "time_in_restricted_area"]


def scenario_of(d):
    """Build the ``Scenario`` of a golden episode file."""
    obstacles = [Obstacle([tuple(v) for v in verts[:n]])
                 for verts, n in zip(d["sc_obstacles"], d["sc_obstacle_nvert"])]
    agents = [AgentSpec(str(i), tuple(s), tuple(g), float(h), float(v))
              for i, s, g, h, v in zip(d["sc_agent_ids"], d["sc_agent_start"], d["sc_agent_goal"],
                                       d["sc_agent_heading"], d["sc_agent_speed"])]
    routes = []
    if "sc_route_ids" in d:
        routes = [Route(str(i), [tuple(float(c) for c in p) for p in wps[:n]], float(v))
                  for i, wps, n, v in zip(d["sc_route_ids"], d["sc_route_waypoints"],
                                          d["sc_route_nwp"], d["sc_route_speed"])]
    return Scenario(center=tuple(d["sc_center"]), sector=[tuple(v) for v in d["sc_sector"]],
                    obstacles=obstacles, agents=agents, intruder_routes=routes)


def setup(d, **sizes):
    meta = json.loads(str(d["meta"]))["params"]
    assert meta["altitude"] == 350.0 and list(d["metric_keys"][1:]) == [
        "flight_time", "waypoint_reached", "intrusion_events", "intrusion_time",
        "sector_exit_events", "time_outside_sector", "restricted_area_events",
        "time_in_restricted_area"]
    params = EnvParams(action_frequency=int(meta["action_frequency"]),
                       time_limit=meta["episode_time_limit"],
                       intrusion_nm=meta["intrusion_distance"], goal_km=meta["distance_margin"],
                       d_heading=meta["d_heading"], d_speed=meta["d_speed"])
    weights = RewardWeights(meta["reach_reward"], meta["drift_penalty"], meta["intrusion_penalty"],
                            meta["restricted_area_penalty"], meta["sector_exit_penalty"])
    return scenario_np.to_arrays(scenario_of(d), **sizes), params, weights


class Tally:
    """Keeps the largest difference per name and the number of unequal exact values."""

    def __init__(self):
        self.worst = {}
        self.unequal = {}

    def close(self, name, got, want):
        got, want = np.asarray(got, float), np.asarray(want, float)
        diff = float(np.abs(got - want).max()) if got.size else 0.0
        assert not np.isnan(diff), f"{name}: NaN in the comparison"
        self.worst[name] = max(self.worst.get(name, 0.0), diff)

    def exact(self, name, got, want):
        n = int(np.sum(np.asarray(got) != np.asarray(want)))
        self.unequal[name] = self.unequal.get(name, 0) + n


def metric_matrix(state, n):
    return np.stack([np.asarray(getattr(state.metrics, f), float)[:n] for f in METRIC_FIELDS], 1)


def replay(d, mode, **sizes):
    """Replay one episode. Give a ``Tally`` of the differences to BlueSky.

    mode "eager": plain JAX, one second at a time. All seconds are compared.
    mode "jit": ``jit`` of ``env.step``. The state is compared at the end of each
    decision. An aircraft that was removed is compared with its last record.
    """
    d = {name: d[name] for name in d.files}    # an npz file unpacks an array at each access
    sc, params, weights = setup(d, **sizes)
    n = d["lat"].shape[1]
    tally = Tally()
    state = env.reset(sc, params)

    def compare_state(state, k, rows, aux=None):
        for name in STATE:
            tally.close(name, np.asarray(getattr(state.ac, name))[:n][rows], d[name][k][rows])
        for name, src in COPIES.items():
            tally.close(name, np.asarray(getattr(state.ac, src))[:n][rows], d[name][k][rows])
        if aux is not None:
            for name, get in AUX.items():
                tally.close(name, np.asarray(get(aux))[:n][rows], d[name][k][rows])

    def compare_metrics(state, k):
        got, want = metric_matrix(state, n), d["metrics"][k][:, 1:]
        for j, name in enumerate(METRIC_FIELDS):
            tally.exact(name, got[:, j], want[:, j])

    assert np.array_equal(np.asarray(state.alive)[:n], d["alive"][0])
    assert not np.asarray(state.alive)[n:].any()
    compare_state(state, 0, d["alive"][0])
    compare_metrics(state, 0)

    step = jax.jit(partial(env.step, params=params))
    reward = base_reward if mode == "eager" else jax.jit(partial(base_reward, weights=weights))
    last_row = np.zeros(n, int)                # last second with a record, per aircraft
    total = np.zeros(n)
    for t in range(d["actions"].shape[0]):
        action = np.zeros((sc.ac_mask.shape[0], 2))    # a new array: never change one given to jit
        k0, k1 = int(d["decision_start_second"][t]), int(d["decision_end_second"][t])
        alive0 = np.asarray(state.alive)[:n]
        tally.exact("alive", alive0, d["terminated"][t] >= 0)
        action[:n] = np.where(alive0[:, None], d["actions"][t], 0.0)
        if mode == "eager":
            before = state
            state = env.apply_action(state, sc, action, params)
            for k in range(k0 + 1, k0 + 1 + params.action_frequency):
                flew = np.asarray(state.alive)[:n]
                state, aux = env.substep(state, sc, params)
                if k <= k1:
                    tally.exact("alive", flew, d["alive"][k])
                    compare_state(state, k, flew, aux)
                    compare_metrics(state, k)
                else:
                    assert not flew.any(), "the replay flies longer than the record"
            state, events, done = env.end_decision(before, state, sc, params)
            rew = base_reward(state, sc, events, weights)
        else:
            state, events, done = step(state, sc, action)
            rew = reward(state, sc, events)
        tally.exact("time", float(state.time), k1)
        for i in range(n):
            if alive0[i]:
                last_row[i] = max(k for k in range(k0, k1 + 1) if d["alive"][k, i])
        rows = np.arange(n)
        for name in STATE:                     # also the aircraft removed before this decision
            tally.close(name, np.asarray(getattr(state.ac, name))[:n], d[name][last_row, rows])
        compare_metrics(state, k1)
        tally.exact("terminated", np.asarray(done.terminated)[:n][alive0],
                    d["terminated"][t][alive0] == 1)
        tally.exact("truncated", np.asarray(done.truncated)[:n][alive0],
                    d["truncated"][t][alive0] == 1)
        tally.close("reward", np.asarray(rew)[:n][alive0], d["rewards"][t][alive0])
        total = total + np.where(alive0, np.asarray(rew)[:n], 0.0)
        tally.close("total_reward", total, d["metrics"][k1][:, 0])
        last = t == d["actions"].shape[0] - 1
        tally.exact("episode_end", bool(done.episode), last)
    return tally
