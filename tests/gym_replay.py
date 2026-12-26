"""Replay of the recorded BlueSky Gym episodes (``tests/golden/gym_*.npz``) on the tasks.

The record of an episode has one state per simulator update (row 0 = after the
reset), and per decision the action, the observation, the reward, the end flags
and the info (``scripts/record_golden_gym.py``).

``flight`` replays the flight update by update and gives the largest difference
per field. ``decisions`` replays the task step by step and gives the largest
difference per output. A difference of 0 means the same bits.
"""

import json
from pathlib import Path

import jax
import numpy as np

GOLDEN = Path(__file__).parent / "golden"

STATE = ("lat", "lon", "hdg", "tas", "cas", "ax", "selspd", "ap_trk", "distflown")
AUX = ("ap_tas", "tgt_hdg", "tgt_tas")
PERF = ("drag", "max_thrust", "thrust", "fuelflow", "axmax")


def load(name):
    """Give the arrays and the meta of ``tests/golden/gym_<name>.npz``."""
    with np.load(GOLDEN / f"gym_{name}.npz") as d:
        arrays = {k: d[k] for k in d.files}
    return arrays, json.loads(str(arrays.pop("meta")))


def worst(a, b):
    """Give the largest absolute difference of two arrays. NaN at the same place is equal."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise AssertionError(f"shapes {a.shape} and {b.shape}")
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    if np.any(np.isnan(diff)):
        return float("inf")
    return float(diff.max()) if diff.size else 0.0


def add(out, key, value):
    out[key] = max(out.get(key, 0.0), value)


def track_times_speed(cos, sin, rec_cos, rec_sin, rec_vx, rec_vy, norm_x=150.0, norm_y=150.0):
    """Give the largest ``track difference * relative speed`` of the intruder slots, in m/s.

    The track of an intruder is the angle of its relative velocity. A round-off ``e`` (m/s) of
    that velocity moves the angle by about ``e / relative speed``, so the difference of
    ``cos_track`` and ``sin_track`` has no upper limit when the relative speed goes to 0. The
    product with the relative speed is the velocity error across the vector, and that has one.
    rec_vx, rec_vy: the recorded relative velocity, divided by ``norm_x``, ``norm_y``. A relative
    speed of exactly 0 gives 0: the track is not checked there. NaN at the same place is equal.
    """
    speed = np.hypot(norm_x * np.asarray(rec_vx, dtype=float), norm_y * np.asarray(rec_vy, dtype=float))
    values = []
    for new, rec in ((cos, rec_cos), (sin, rec_sin)):
        new, rec = np.asarray(new, dtype=float), np.asarray(rec, dtype=float)
        if new.shape != rec.shape or rec.shape != speed.shape:
            raise AssertionError(f"shapes {new.shape}, {rec.shape} and {speed.shape}")
        value = np.where(np.isnan(new) & np.isnan(rec), 0.0, np.abs(new - rec) * speed)
        if np.any(np.isnan(value)):
            return float("inf")
        values.append(float(value.max()) if value.size else 0.0)
    return max(values)


def distance_m(lat, lon, wpt_lat, wpt_lon):
    """Give the flat-earth distance to a waypoint in m. It is a weight of the drift checks, not a checked value."""
    lat, wpt_lat = np.asarray(lat, dtype=float), np.asarray(wpt_lat, dtype=float)
    north = np.radians(wpt_lat - lat)
    east = np.radians(np.asarray(wpt_lon, dtype=float) - np.asarray(lon, dtype=float)) * np.cos(np.radians((lat + wpt_lat) / 2))
    return 6371000.0 * np.hypot(north, east)


def times(new, rec, weight):
    """Give the largest ``|new - rec| * weight``. NaN at the same place is equal; NaN on one side gives inf."""
    new, rec = np.asarray(new, dtype=float), np.asarray(rec, dtype=float)
    weight = np.asarray(weight, dtype=float)
    if new.shape != rec.shape or rec.shape != weight.shape:
        raise AssertionError(f"shapes {new.shape}, {rec.shape} and {weight.shape}")
    value = np.where(np.isnan(new) & np.isnan(rec), 0.0, np.abs(new - rec) * weight)
    if np.any(np.isnan(value)):
        return float("inf")
    return float(value.max()) if value.size else 0.0


class DriftSums:
    """The weighted checks of the values that take the drift to a waypoint.

    The drift is ``heading - bearing to the waypoint``. A position round-off ``e`` (m) moves the
    bearing by about ``e / distance``, so the difference of a drift value has no upper limit when
    the aircraft comes near the waypoint. The product with the distance has one.

    - ``obs_drift_times_distance``: difference of ``cos_drift`` or ``sin_drift`` times the recorded
      distance to the waypoint, in m.
    - ``reward_times_distance``: difference of the reward of a decision times the distance at the
      state that gives its drift.
    - ``total_reward_times_distance`` and ``average_drift_times_distance``: these values are sums
      over the decisions, so the difference is divided by the sum of ``1 / distance`` (for the
      average: by the mean of ``1 / distance``, with the same count of drift values per decision).

    distance: ``[observations, slots]`` in m, the recorded distance at each observation.
    reward_at: 1 if the reward of decision ``k`` takes the drift of observation ``k + 1`` (the end of
    the decision), 0 if it takes that of observation ``k``, None if the reward takes no drift.
    A distance of exactly 0 gives 0: the value is not checked there.
    """

    def __init__(self, distance, reward_at):
        self.distance, self.reward_at = np.asarray(distance, dtype=float), reward_at
        self.inverse_sum, self.count = 0.0, 0

    def obs(self, out, k, cos, sin, rec_cos, rec_sin):
        weight = np.broadcast_to(self.distance[k], np.shape(rec_cos))
        add(out, "obs_drift_times_distance", max(times(cos, rec_cos, weight), times(sin, rec_sin, weight)))

    def reward(self, out, k, reward, rec_reward, total, rec_total, average, rec_average):
        """reward: ``[agents]``. total, average: the sums after decision ``k`` (None: no such value)."""
        if self.reward_at is None:
            return
        weight = np.broadcast_to(self.distance[k + self.reward_at], np.shape(rec_reward))
        add(out, "reward_times_distance", times(reward, rec_reward, weight))
        with np.errstate(divide="ignore"):
            self.inverse_sum += float(np.sum(1.0 / weight))
        self.count += weight.size
        scale = 1.0 / self.inverse_sum          # 0 after a distance of exactly 0
        if total is not None:
            add(out, "total_reward_times_distance", times(total, rec_total, scale))
        add(out, "average_drift_times_distance", times(average, rec_average, scale * self.count))


def flight(task, scenario, d, n, action_rows, compiled=False, max_updates=None):
    """Replay the flight of the first ``n`` aircraft of a record, update by update.

    action_rows(k): the action array ``[N, ...]`` of decision ``k``. Give the
    largest difference per field over all updates (``reset_<field>`` for row 0).
    """
    fly = jax.jit(task.fly) if compiled else task.fly
    command = jax.jit(task.command) if compiled else task.command
    reset = jax.jit(task.reset) if compiled else task.reset
    state, _, _ = reset(scenario)
    ac = state.ac
    out = {}
    for f in STATE:
        add(out, f"reset_{f}", worst(np.asarray(getattr(ac, f))[:n], d[f][0, :n]))
    update = 0
    for k, end in enumerate(d["decision_end_update"]):
        if max_updates is not None and update >= max_updates:
            break
        ac = command(ac, action_rows(k))
        while update < end:
            ac, aux = fly(ac)
            update += 1
            for f in STATE:
                add(out, f, worst(np.asarray(getattr(ac, f))[:n], d[f][update, :n]))
            for f in AUX:
                add(out, f, worst(np.asarray(getattr(aux, f))[:n], d[f][update, :n]))
            for f in PERF:
                add(out, f, worst(np.asarray(getattr(aux.perf, f))[:n], d[f][update, :n]))
    out["updates"] = update
    return out


def decisions(task, scenario, d, action_rows, compiled=True, state_rows=None, drift=None):
    """Replay a single-agent record through ``task.reset`` and ``task.step``.

    Give the largest difference per output: ``obs_<key>``, ``info_<key>``,
    ``reward``, the state at the end of each decision (``end_<field>``), and the
    count of end flags that are not equal (``terminated``, ``truncated``).
    state_rows: the number of aircraft rows to compare (default: all of the record).
    drift: a ``DriftSums`` (it adds the weighted drift values), or None.
    """
    reset = jax.jit(task.reset) if compiled else task.reset
    step = jax.jit(task.step) if compiled else task.step
    n = d["lat"].shape[1] if state_rows is None else state_rows
    state, obs, info = reset(scenario)
    out = {"terminated": 0, "truncated": 0}

    def check(k, obs, info):
        for key in task.obs_spec:
            add(out, f"obs_{key}", worst(np.asarray(obs[key])[0], d[f"obs_{key}"][k]))
        if "cos_track" in task.obs_spec:
            add(out, "obs_track_times_speed", track_times_speed(
                np.asarray(obs["cos_track"])[0], np.asarray(obs["sin_track"])[0], d["obs_cos_track"][k],
                d["obs_sin_track"][k], d["obs_vx_r"][k], d["obs_vy_r"][k]))
        if drift is not None:
            drift.obs(out, k, np.asarray(obs["cos_drift"])[0], np.asarray(obs["sin_drift"])[0],
                      d["obs_cos_drift"][k], d["obs_sin_drift"][k])
        for key in task.info_keys:
            add(out, f"info_{key}", worst(np.asarray(info[key])[0], d[f"info_{key}"][k]))

    check(0, obs, info)
    total = 0.0
    for k, end in enumerate(d["decision_end_update"]):
        state, s = step(state, scenario, action_rows(k))
        check(k + 1, s.obs, s.info)
        reward = float(np.asarray(s.reward)[0])
        total += reward
        add(out, "reward", abs(reward - float(d["rewards"][k])))
        add(out, "total_reward", abs(total - float(d["info_total_reward"][k + 1])))
        if drift is not None and drift.reward_at is not None:
            drift.reward(out, k, [reward], [float(d["rewards"][k])], total, float(d["info_total_reward"][k + 1]),
                         float(np.asarray(s.info["average_drift"])[0]), float(d["info_average_drift"][k + 1]))
        out["terminated"] += int(bool(np.asarray(s.terminated)[0]) != bool(d["terminated"][k]))
        out["truncated"] += int(bool(np.asarray(s.truncated)[0]) != bool(d["truncated"][k]))
        for f in STATE:
            add(out, f"end_{f}", worst(np.asarray(getattr(state.ac, f))[:n], d[f][end, :n]))
        if bool(np.asarray(s.done)) != (k == len(d["rewards"]) - 1):
            raise AssertionError(f"the episode end is at decision {k}, the record has {len(d['rewards'])}")
    out["decisions"] = len(d["rewards"])
    return out


def agent_actions(d, n_slots):
    """Give ``action_rows`` for a single-agent record: the action in row 0, zeros in the other rows."""
    acts = np.asarray(d["actions"], dtype=float).reshape(len(d["actions"]), -1)

    def rows(k):
        row = np.zeros((n_slots, acts.shape[1]))
        row[0] = acts[k]
        return row
    return rows


def decisions_zoo(task, scenario, d, compiled=True, drift=None):
    """Replay a multi-agent record (flat observation) through ``task.reset`` and ``task.step``.

    Give the largest difference of ``obs``, ``reward``, ``info_<key>`` and of the
    state at the end of each decision, and the count of end flags that are not equal.
    ``obs`` is all columns but the drift and the track of the intruders. ``obs_track`` is the track
    columns (cosine, sine), and ``obs_track_times_speed`` is ``track_times_speed`` of them.
    ``obs_drift`` is the drift columns (0 and 1). drift: a ``DriftSums`` (it adds the weighted
    drift values), or None.
    """
    from hijax_bluesky.tasks.sector_cr import ZOO_NUM_AC_STATE as m
    vx, vy = slice(3 + 2 * m, 3 + 3 * m), slice(3 + 3 * m, 3 + 4 * m)       # divided by 32 and by 66
    cos, sin = slice(3 + 4 * m, 3 + 5 * m), slice(3 + 5 * m, 3 + 6 * m)
    other = np.r_[2:3 + 4 * m, 3 + 6 * m:3 + 7 * m]
    reset = jax.jit(task.reset) if compiled else task.reset
    step = jax.jit(task.step) if compiled else task.step
    state, obs, info = reset(scenario)
    out = {"terminated": 0, "truncated": 0}

    def check(k, obs, info):
        new, rec = np.asarray(obs["obs"]), d["obs"][k]
        if new.shape != rec.shape or new.shape[1] != 3 + 7 * m:
            raise AssertionError(f"shapes {new.shape} and {rec.shape}")
        add(out, "obs", worst(new[:, other], rec[:, other]))
        add(out, "obs_drift", worst(new[:, 0:2], rec[:, 0:2]))
        if drift is not None:
            drift.obs(out, k, new[:, 0], new[:, 1], rec[:, 0], rec[:, 1])
        add(out, "obs_track", worst(new[:, 3 + 4 * m:3 + 6 * m], rec[:, 3 + 4 * m:3 + 6 * m]))
        add(out, "obs_track_times_speed", track_times_speed(
            new[:, cos], new[:, sin], rec[:, cos], rec[:, sin], rec[:, vx], rec[:, vy], 32.0, 66.0))
        for key in task.info_keys:
            add(out, f"info_{key}", worst(np.asarray(info[key])[0], d[f"info_{key}"][k]))

    check(0, obs, info)
    for k, end in enumerate(d["decision_end_update"]):
        state, s = step(state, scenario, np.asarray(d["actions"][k], dtype=float))
        check(k + 1, s.obs, s.info)
        add(out, "reward", worst(s.reward, d["rewards"][k]))
        if drift is not None:
            drift.reward(out, k, np.asarray(s.reward), d["rewards"][k],
                         float(np.asarray(s.info["total_reward"])[0]), float(d["info_total_reward"][k + 1]),
                         float(np.asarray(s.info["average_drift"])[0]), float(d["info_average_drift"][k + 1]))
        out["terminated"] += int(np.sum(np.asarray(s.terminated) != d["terminated"][k]))
        out["truncated"] += int(np.sum(np.asarray(s.truncated) != d["truncated"][k]))
        for f in STATE:
            add(out, f"end_{f}", worst(getattr(state.ac, f), d[f][end]))
    out["decisions"] = len(d["rewards"])
    out["ended"] = int(bool(np.asarray(s.done)))
    return out
