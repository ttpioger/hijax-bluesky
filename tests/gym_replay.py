"""Replay of the recorded BlueSky Gym episodes (``tests/golden/gym_*.npz``) on the tasks.

The record of an episode has one state per simulator update (row 0 = after the
reset), and per decision the action, the observation, the reward, the end flags
and the info (``scripts/record_golden_gym.py``).

``flight`` replays the flight update by update and gives the largest difference
per field. ``decisions`` replays the task step by step and gives the largest
difference per output. A difference of 0 means the same bits.
"""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

GOLDEN = Path(__file__).parent / "golden"

STATE = ("lat", "lon", "hdg", "tas", "cas", "ax", "selspd", "ap_trk", "distflown")
AUX = ("ap_tas", "tgt_hdg", "tgt_tas")
PERF = ("drag", "max_thrust", "thrust", "fuelflow", "axmax")
MERGE_VERTICAL_STATE = ("alt", "vs", "selalt", "selvs")
# record field -> field of ``kinematics.VerticalAux`` (descent and vertical_cr)
VERTICAL_AUX = {"ap_tas": "ap_tas", "tgt_hdg": "tgt_hdg", "tgt_tas": "tgt_tas", "phase": "phase",
                "vmin": "vmin_cas", "vmax": "vmax_cas", "ap_vs": "ap_vs", "tgt_alt": "tgt_alt",
                "tgt_vs": "tgt_vs", "swaltsel": "altsel"}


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


_COMPILED = {}


def function(task, name, compiled):
    """Give the method ``name`` of a task, plain or with ``jit``. Tasks with the same ``jit_key`` share it."""
    if not compiled:
        return getattr(task, name)
    key = (type(task), task.jit_key(), name)
    if key not in _COMPILED:
        _COMPILED[key] = jax.jit(getattr(task, name))
    return _COMPILED[key]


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
    fly = function(task, "fly", compiled)
    command = function(task, "command", compiled)
    reset = function(task, "reset", compiled)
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


def signs(a, b):
    """Give the count of values with another sign bit: 0.0 and -0.0 are not the same."""
    return int(np.sum(np.signbit(np.asarray(a, dtype=float)) != np.signbit(np.asarray(b, dtype=float))))


def flight_vertical(task, scenario, d, n, action_rows, compiled=False, max_updates=None):
    """Replay descent or vertical_cr update by update, with the vertical state and its targets.

    As ``flight``, with ``alt``, ``vs``, ``selalt``, ``selvs`` and the fields of ``VERTICAL_AUX``.
    ``vs_signs`` counts the vertical speeds with another sign bit (-0.0). The record has no
    ``swaltsel`` at the reset (row 0 is NaN).
    """
    fly = function(task, "fly", compiled)
    command = function(task, "command", compiled)
    reset = function(task, "reset", compiled)
    if not np.all(np.isnan(d["swaltsel"][0])):
        raise AssertionError("row 0 of swaltsel has a value")
    ac = reset(scenario)[0].ac
    out = {}
    for f in STATE + MERGE_VERTICAL_STATE:
        add(out, f"reset_{f}", worst(np.asarray(getattr(ac, f))[:n], d[f][0, :n]))
    update = 0
    for k, end in enumerate(d["decision_end_update"]):
        if max_updates is not None and update >= max_updates:
            break
        ac = command(ac, action_rows(k))
        while update < end:
            ac, aux = fly(ac)
            update += 1
            for f in STATE + MERGE_VERTICAL_STATE:
                add(out, f, worst(np.asarray(getattr(ac, f))[:n], d[f][update, :n]))
            for f, name in VERTICAL_AUX.items():
                add(out, f, worst(np.asarray(getattr(aux, name))[:n], d[f][update, :n]))
            for f in PERF:
                add(out, f, worst(np.asarray(getattr(aux.perf, f))[:n], d[f][update, :n]))
            out["vs_signs"] = out.get("vs_signs", 0) + signs(np.asarray(ac.vs)[:n], d["vs"][update, :n])
    out["updates"] = update
    return out


class MergeRouteChecks:
    """Weighted checks of the intruder route, using only recorded weights.

    ``distance[u]`` is the distance from the recorded position before update
    ``u`` to the recorded active waypoint after that update. ``frozen`` keeps
    the distance of the last update with LNAV on after the route ends. The
    heading check is ``heading error [rad] * frozen distance [m]``, in m.

    At and after the first update with LNAV off, ``since`` is the recorded
    distance flown since the last LNAV-on update. The position check subtracts
    the position-error vector of that last LNAV-on row, then computes
    ``post-end position error [m] * frozen distance / since``. It estimates the
    same heading error at the frozen waypoint distance. The first off update
    has a positive ``since`` because route logic runs before that update's
    flight. Both checks are zero where their weight is not defined; the ordinary
    state comparisons still apply there.
    """

    def __init__(self, d, n):
        self.d, self.n = d, n
        updates = d["lat"].shape[0]
        self.distance = np.zeros((updates, n), dtype=float)
        pre_lat, pre_lon = d["lat"][:-1, :n], d["lon"][:-1, :n]
        self.distance[1:] = 6371000.0 * np.hypot(
            np.radians(d["actwp_lat"][1:, :n] - pre_lat),
            np.radians(d["actwp_lon"][1:, :n] - pre_lon) * np.cos(np.radians(pre_lat)))
        self.on = np.asarray(d["swlnav"][:updates, :n] > 0)
        self.frozen = np.zeros_like(self.distance)
        for u in range(1, updates):
            self.frozen[u] = np.where(self.on[u], self.distance[u], self.frozen[u - 1])
        self.after = np.zeros((updates, n), dtype=bool)
        self.since = np.zeros_like(self.distance)
        self.end = np.full(n, -1, dtype=int)
        self.base_lat, self.base_lon = np.zeros(n), np.zeros(n)
        for i in range(1, n):
            transitions = np.flatnonzero(self.on[:-1, i] & ~self.on[1:, i]) + 1
            if not transitions.size:
                continue
            end = int(transitions[0])
            self.end[i] = end
            self.after[end:, i] = True
            self.since[end:, i] = (np.asarray(d["distflown"][end:, i], dtype=float)
                                   - float(d["distflown"][end - 1, i]))

    @staticmethod
    def _weighted(value, weight):
        value, weight = np.asarray(value, dtype=float), np.asarray(weight, dtype=float)
        if value.shape != weight.shape:
            raise AssertionError(f"shapes {value.shape} and {weight.shape}")
        # Mask before multiplying: a NaN with an undefined weight is not a
        # failed check, while a NaN with a real weight is one.
        result = np.zeros_like(value)
        np.multiply(np.abs(value), weight, out=result, where=weight != 0.0)
        if np.any(np.isnan(result)):
            return float("inf")
        return float(result.max()) if result.size else 0.0

    def capture(self, u, ac):
        """Save the position error on the last LNAV-on row of each route."""
        capture = self.end == u + 1
        if not np.any(capture):
            return
        self.base_lat[capture] = np.asarray(ac.lat)[capture] - self.d["lat"][u, capture]
        self.base_lon[capture] = np.asarray(ac.lon)[capture] - self.d["lon"][u, capture]

    def update(self, out, u, ac):
        """Add the two weighted differences of update ``u`` to ``out``."""
        self.capture(u, ac)
        n = self.n
        new_hdg = np.asarray(ac.hdg)[1:n]
        rec_hdg = np.asarray(self.d["hdg"][u, 1:n], dtype=float)
        error = np.radians(np.abs((new_hdg - rec_hdg + 180.0) % 360.0 - 180.0))
        add(out, "intruder_heading_times_distance",
            self._weighted(error, self.frozen[u, 1:n]))

        valid = self.after[u, 1:n] & (self.since[u, 1:n] > 0.0)
        weight = np.zeros(n - 1, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            weight[valid] = self.frozen[u, 1:n][valid] / self.since[u, 1:n][valid]
        rec_lat = np.asarray(self.d["lat"][u, :n], dtype=float)
        rec_lon = np.asarray(self.d["lon"][u, :n], dtype=float)
        lat_error = np.asarray(ac.lat)[:n] - rec_lat
        lon_error = np.asarray(ac.lon)[:n] - rec_lon
        after = self.after[u] & (self.end > 0)
        lat_error[after] -= self.base_lat[after]
        lon_error[after] -= self.base_lon[after]
        position = 6371000.0 * np.hypot(
            np.radians(lat_error[1:n]),
            np.radians(lon_error[1:n]) * np.cos(np.radians(rec_lat[1:n])))
        add(out, "intruder_position_after_route_end", self._weighted(position, weight))


def flight_merge(task, scenario, d, n, action_rows, compiled=False, max_updates=None):
    """Replay merge update by update, including its LNAV route state.

    BlueSky executes the queued route commands at update 1, whereas the port
    initializes them in ``route.init`` at reset. Thus aircraft state is compared
    at reset, but route fields are compared from update 1 onward. The actual
    level-flight vertical state and VNAV-off flag are compared too. The unused
    vertical-autopilot outputs ``ap_vs`` and ``tgt_vs`` belong to P5 and are not
    modeled by this task.
    """
    reset = function(task, "reset", compiled)
    command = function(task, "command_state", compiled)
    fly = function(task, "flight_update", compiled)
    state, _, _ = reset(scenario)
    out = {}
    route_checks = MergeRouteChecks(d, n)
    route_checks.capture(0, state.ac)
    for f in STATE + MERGE_VERTICAL_STATE:
        add(out, f"reset_{f}", worst(np.asarray(getattr(state.ac, f))[:n], d[f][0, :n]))
    route_fields = {
        "swlnav": lambda s: s.lnav.on,
        "actwp_lat": lambda s: s.lnav.wp_lat,
        "actwp_lon": lambda s: s.lnav.wp_lon,
        "swlastwp": lambda s: s.lnav.last,
        "swvnav": lambda s: np.zeros_like(np.asarray(s.lnav.on), dtype=float),
        "turndist": lambda s: s.lnav.turndist,
        "curlegdir": lambda s: s.lnav.legdir,
    }
    update = 0
    for k, end in enumerate(d["decision_end_update"]):
        if max_updates is not None and update >= max_updates:
            break
        state = command(state, action_rows(k))
        while update < end:
            state, aux = fly(state, scenario)
            update += 1
            ac = state.ac
            for f in STATE:
                add(out, f, worst(np.asarray(getattr(ac, f))[:n], d[f][update, :n]))
            for f in AUX:
                add(out, f, worst(np.asarray(getattr(aux, f))[:n], d[f][update, :n]))
            for f in PERF + MERGE_VERTICAL_STATE:
                add(out, f, worst(np.asarray(getattr(ac if f in MERGE_VERTICAL_STATE else aux.perf, f))[:n],
                                  d[f][update, :n]))
            for f, get in route_fields.items():
                add(out, f, worst(np.asarray(get(state), dtype=float)[:n], d[f][update, :n]))
            route_checks.update(out, update, ac)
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
    reset = function(task, "reset", compiled)
    step = function(task, "step", compiled)
    n = d["lat"].shape[1] if state_rows is None else state_rows
    state, obs, info = reset(scenario)
    out = {"terminated": 0, "truncated": 0}
    fields = STATE + (MERGE_VERTICAL_STATE if "altitude" in task.obs_spec else ())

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
        for f in fields:
            add(out, f"end_{f}", worst(np.asarray(getattr(state.ac, f))[:n], d[f][end, :n]))
        if bool(np.asarray(s.done)) != (k == len(d["rewards"]) - 1):
            raise AssertionError(f"the episode end is at decision {k}, the record has {len(d['rewards'])}")
    out["decisions"] = len(d["rewards"])
    return out


def decisions_on_record(task, scenario, d, n):
    """The decisions of a vertical task in plain JAX, with the flight taken from the record.

    ``task.step`` runs as it is, but its flight gives the recorded aircraft at the end of the decision.
    So the observation, the reward, the end flags and the info are checked in plain JAX at each decision,
    without the slow plain flight (it has its own test). The ``end_`` values come from the record too, so they
    are always equal here: only the flight tests check them.
    """
    class OnRecord(type(task)):
        def command(self, ac, action):
            return ac._replace(**action)

        def fly(self, ac):
            return ac, None

    fields, end = STATE + MERGE_VERTICAL_STATE, d["decision_end_update"]
    return decisions(OnRecord(**dataclasses.asdict(task)), scenario, d,
                     lambda k: {f: jnp.asarray(d[f][end[k], :n]) for f in fields}, compiled=False, state_rows=n)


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
    reset = function(task, "reset", compiled)
    step = function(task, "step", compiled)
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
