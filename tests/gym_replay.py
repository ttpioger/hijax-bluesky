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


def decisions(task, scenario, d, action_rows, compiled=True, state_rows=None):
    """Replay a single-agent record through ``task.reset`` and ``task.step``.

    Give the largest difference per output: ``obs_<key>``, ``info_<key>``,
    ``reward``, the state at the end of each decision (``end_<field>``), and the
    count of end flags that are not equal (``terminated``, ``truncated``).
    state_rows: the number of aircraft rows to compare (default: all of the record).
    """
    reset = jax.jit(task.reset) if compiled else task.reset
    step = jax.jit(task.step) if compiled else task.step
    n = d["lat"].shape[1] if state_rows is None else state_rows
    state, obs, info = reset(scenario)
    out = {"terminated": 0, "truncated": 0}

    def check(k, obs, info):
        for key in task.obs_spec:
            add(out, f"obs_{key}", worst(np.asarray(obs[key])[0], d[f"obs_{key}"][k]))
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


def decisions_zoo(task, scenario, d, compiled=True):
    """Replay a multi-agent record (flat observation) through ``task.reset`` and ``task.step``.

    Give the largest difference of ``obs``, ``reward``, ``info_<key>`` and of the
    state at the end of each decision, and the count of end flags that are not equal.
    """
    reset = jax.jit(task.reset) if compiled else task.reset
    step = jax.jit(task.step) if compiled else task.step
    state, obs, info = reset(scenario)
    out = {"terminated": 0, "truncated": 0}

    def check(k, obs, info):
        add(out, "obs", worst(obs["obs"], d["obs"][k]))
        for key in task.info_keys:
            add(out, f"info_{key}", worst(np.asarray(info[key])[0], d[f"info_{key}"][k]))

    check(0, obs, info)
    for k, end in enumerate(d["decision_end_update"]):
        state, s = step(state, scenario, np.asarray(d["actions"][k], dtype=float))
        check(k + 1, s.obs, s.info)
        add(out, "reward", worst(s.reward, d["rewards"][k]))
        out["terminated"] += int(np.sum(np.asarray(s.terminated) != d["terminated"][k]))
        out["truncated"] += int(np.sum(np.asarray(s.truncated) != d["truncated"][k]))
        for f in STATE:
            add(out, f"end_{f}", worst(getattr(state.ac, f), d[f][end]))
    out["decisions"] = len(d["rewards"])
    out["ended"] = int(bool(np.asarray(s.done)))
    return out
