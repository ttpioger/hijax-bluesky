"""Rule 1 of the proof (D84): do both simulators give the learner the same numbers? (step P8)

    .venv/bin/python scripts/check_pair.py runs/p8_merge_bluesky_seed2000 runs/p8_merge_port_seed2000 --env MergeEnv-v0
    .venv/bin/python scripts/check_pair.py runs/p8_merge_port_seed2000 --env MergeEnv-v0 --simulator port --episode 99

Two runs: compares the checksums, episode by episode. Every different episode is flown again in both simulators and explained, up to
and including the first one where the actions of the two trainings differ. After that the trainings fly different flights, and
rules 3 and 4 take over; the result names that step (``compared_decisions``). In an episode, each decision with equal
actions before it is checked:

- a float64 difference must be within the approved limits of the tests (``STEP_LIMIT``, read from ``tests/``, not copied);
- an end flag or a counter may differ only if the distance is within its limit of the threshold (merge: 4, 10 or 20 NM). The flights
  are then really different, so the rest of that episode is not checked.

Output: ``results/<name>_pair.json``.

One run: flies an episode again and compares its checksum with the stored one.

To reach episode k, the server does k resets with one update after each (``skip`` in ``env_server.py``), about 46 ms per episode for merge
in BlueSky. Run it with the Python of the port: the limits are in the tests.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from env_client import ROOT, EpisodeSum, Server, decision_bytes, float32_bytes, read_actions, read_rows, split_info, write_json

CHECKED = ("episode", "first_decision", "decisions", "terminated", "truncated", "checksum")


def limits_of_the_tests(env_id):
    """Give the limits per value, and ``WRAPPER_LIMIT`` (D31): the limit of a reward with no drift and of the numbers of ``info``."""
    sys.path.insert(0, str(ROOT / "tests"))
    import test_gym_tasks
    import test_vertical_tasks
    limits = test_gym_tasks.STEP_LIMIT["merge"] if env_id == "MergeEnv-v0" else test_vertical_tasks.STEP_LIMIT["descent"]
    return {"reward": test_gym_tasks.WRAPPER_LIMIT, **limits}, test_gym_tasks.WRAPPER_LIMIT


def differences(env_id, a, b):
    """Give the largest float64 difference per observation key and of the reward, with the weights of the tests.

    a and b: ``(obs, reward)`` of one decision (reward None: after a reset). Merge: the drift is weighted with the distance to the
    waypoint in m (D15), the track of an intruder with the relative speed in m/s (D10), as in ``tests/gym_replay.py``.
    """
    (x, rx), (y, ry) = a, b
    f = lambda v: np.asarray(v, float)
    weight = {k: 1.0 for k in x}
    metres = 1.0
    name = {k: f"obs_{k}" for k in x}
    if env_id == "MergeEnv-v0":
        metres = f(x["waypoint_distance"])[0] * 250 * 1852.0
        speed = np.hypot(150 * f(x["vx_r"]), 150 * f(x["vy_r"]))
        for k in ("cos_drift", "sin_drift"):
            weight[k], name[k] = metres, "obs_drift_times_distance"
        for k in ("cos_track", "sin_track"):
            weight[k], name[k] = speed, "obs_track_times_speed"
    out = {}
    for k in x:
        out[name[k]] = max(out.get(name[k], 0.0), float(np.max(np.abs(f(x[k]) - f(y[k])) * weight[k])))
    if rx is not None:
        out["reward_times_distance" if env_id == "MergeEnv-v0" else "reward"] = abs(rx - ry) * metres
    return out


def fly_again(server, env_id, seed, episode, actions, skipped=0):
    """Fly episode ``episode`` of a training again. Give ``checksum, [(obs, reward, terminated, truncated, info), ...]``.

    skipped: the episodes that the server has already skipped for this seed (0: the server starts at the seed).
    """
    for k in range(skipped, episode):
        server.call("skip", seed if k == 0 else None)
    obs, info = server.call("reset", seed if episode == 0 else None)
    total, decisions = EpisodeSum(env_id, obs), [(obs, None, False, False, info)]
    for action in actions:
        obs, reward, terminated, truncated, info = server.call("step", action)
        total.step(action, obs, reward, terminated, truncated, info)
        decisions.append((obs, float(reward), bool(terminated), bool(truncated), info))
        if terminated or truncated:
            break
    return total.row()["checksum"], decisions


def actions_of(folder, row, size):
    first = int(row["first_decision"])
    return read_actions(folder, size)[first:first + int(row["decisions"])]


def near_threshold(env_id, a, b, limits):
    """Tell if the changed counters and end flags of a decision come from a distance at its threshold.

    a, b: ``(obs, reward, terminated, truncated, info)``. Give ``explained, reward`` : the part of the reward difference that the changed
    counters make. Merge: reaching the fix (10 NM, reward 1), the runway (20 NM, the end) and an intruder (4 NM, reward -1). The
    observation holds the five nearest intruders; a change by another intruder is not explained.
    """
    if env_id != "MergeEnv-v0" or a[3] != b[3]:
        return False, 0.0
    (fa, ia), (fb, ib) = ([v[4]["faf_reach"], v[4]["total_intrusions"]] for v in (a, b))
    at = lambda key, threshold: sum(np.minimum(abs(np.asarray(a[0][key], float) * 250 - threshold),
                                               abs(np.asarray(b[0][key], float) * 250 - threshold)) <= 250 * limits[f"obs_{key}"])
    ok = at("intruder_distance", 4.0) >= abs(ia - ib) and (a[2] != b[2]) == (2 in (fa, fb) and fa != fb)
    if fa != fb:
        ok &= at("waypoint_distance", {(0, 1): 10.0, (1, 2): 20.0}.get((min(fa, fb), max(fa, fb)), np.nan)) == 1
    return bool(ok), float((fa >= 1) - (fb >= 1) - (ia - ib))


def explain(env_id, one, other, limits, checked=None):
    """Judge an episode that both simulators flew again. checked: the number of equal actions at its start (None: all).

    one, other: what ``fly_again`` gives. Decision 0 is the reset. Give ``ok`` and the first decision that differs for the learner.
    """
    last = min(len(one), len(other)) - 1
    last = last if checked is None else min(last, checked)
    out = {"ok": True, "decision": None, "different_decisions": 0, "checked_decisions": last, "at_a_threshold": None,
           "largest_differences": {}, "over_the_limit": {}}
    for k in range(last + 1):
        a, b = one[k], other[k]
        ca, cb = (list(split_info(env_id, v[4])[0].values()) for v in (a, b))
        same = float32_bytes(a[0]) == float32_bytes(b[0]) and ca == cb if k == 0 else decision_bytes(*a[:4], ca) == decision_bytes(*b[:4], cb)
        flip = a[2:4] != b[2:4] or ca != cb
        explained, moved = near_threshold(env_id, a, b, limits) if flip and k else (not flip, 0.0)
        found = differences(env_id, a[:2], (b[0], None if b[1] is None else b[1] + moved))
        over = {n: v for n, v in found.items() if not v <= limits.get(n, 0.0)}
        for n, v in found.items():
            out["largest_differences"][n] = max(out["largest_differences"].get(n, 0.0), v)
        if not same:
            out["different_decisions"] += 1
            out["decision"] = k if out["decision"] is None else out["decision"]
        if over or not explained:
            return {**out, "ok": False, "over_the_limit": over, "wrong_decision": k, "end_flags_and_counters_equal": not flip}
        if flip:
            return {**out, "at_a_threshold": k, "checked_decisions": k}
    if checked is None and len(one) != len(other):
        return {**out, "ok": False, "reason": "one flight is longer"}
    return out


def info_over(row, other, limits, info_limit):
    """Give the numbers of ``info`` (and the return) that differ too much in an episode with equal checksums.

    The drift to a waypoint has no fixed limit (D15). Merge: the sums are weighted with the distances as in ``gym_replay.DriftSums``.
    A difference within ``WRAPPER_LIMIT`` (D31) always passes.
    """
    inverse, n = float(row.get("inverse_distance", 0.0)), int(row["decisions"])
    allowed = {"average_drift": limits.get("average_drift_times_distance", 0.0) * inverse / n}
    total = limits.get("total_reward_times_distance", 0.0) * inverse
    allowed.update({"return": total, "total_reward": total})
    names = [k for k in row if k not in CHECKED + ("inverse_distance",)]
    change = {k: abs(float(row[k]) - float(other[k])) for k in names}
    return change, {k: v for k, v in change.items() if not v <= max(info_limit, allowed.get(k, 0.0))}


def equal_start(x, y):
    """Give the number of equal actions at the start of two episodes."""
    n = min(len(x), len(y))
    other = np.flatnonzero((x[:n] != y[:n]).any(axis=1))
    return int(other[0]) if len(other) else n


def compare(first, second, env_id, seed, pythons=(None, None), simulators=("bluesky", "port"), paths=(None, None)):
    """Judge rule 1 for two run folders."""
    a, b = read_rows(first), read_rows(second)
    limits, info_limit = limits_of_the_tests(env_id)
    with Server(simulators[0], env_id, pythons[0], path=paths[0]) as server:
        size = len(server.facts["action"][0])
    worst, wrong, to_explain, diverged = {}, [], [], None
    for k, (x, y) in enumerate(zip(a, b)):
        if all(x[c] == y[c] for c in CHECKED):
            change, over = info_over(x, y, limits, info_limit)
            worst = {n: max(worst.get(n, 0.0), v) for n, v in change.items()}
            if over:
                wrong.append({"episode": k, "info_over_the_limit": over})
            continue
        u, v = actions_of(first, x, size), actions_of(second, y, size)
        n = equal_start(u, v)
        to_explain.append((k, n, (u, v), (x["checksum"], y["checksum"])))
        if n < max(len(u), len(v)):
            diverged = int(x["first_decision"]) + n
            break

    def fly(side):
        """Fly the different episodes again in one simulator, in one pass. Each run has its own actions."""
        out, done = [], 0
        if to_explain:
            with Server(simulators[side], env_id, pythons[side], path=paths[side]) as server:
                for k, _, actions, _ in to_explain:
                    out.append(fly_again(server, env_id, seed, k, actions[side], done))
                    done = k + 1
        return out

    with ThreadPoolExecutor(2) as pool:
        flights = list(pool.map(fly, (0, 1)))
    found = []
    for (k, n, _, stored), (c1, one), (c2, other) in zip(to_explain, *flights):
        result = {"episode": k, "first_decision_of_the_episode": int(a[k]["first_decision"]),
                  "flown_again_as_stored": (c1, c2) == stored, **explain(env_id, one, other, limits, n)}
        if result["decision"] is None and not found:
            result.update(ok=False, reason="the actions differ although the learner had equal numbers until then")
        result["ok"] = result["ok"] and result["flown_again_as_stored"]
        found.append(result)
    lengths = diverged is None and len(a) != len(b)
    ok = not wrong and not lengths and all(r["ok"] for r in found)
    return {"words": "same" if ok else "error in the port", "episodes": [len(a), len(b)],
            "different_episodes_in_total": sum(x["checksum"] != y["checksum"] for x, y in zip(a, b)),
            "compared_decisions": sum(int(r["decisions"]) for r in a) if diverged is None else diverged,
            "actions_differ_from_decision": diverged, "first_difference": found[0] if found else None,
            "explained_episodes": found, "wrong_info": wrong, "another_number_of_episodes": lengths,
            "largest_difference_of_info_in_equal_episodes": worst, "info_limit": info_limit}


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="one run folder, or two: BlueSky first, then the port")
    parser.add_argument("--env", required=True)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--simulator", choices=("bluesky", "port"))
    args = parser.parse_args()
    about = [json.loads((ROOT / "results" / f"{run.name}_summary.json").read_text()) for run in args.runs]
    seed = about[0]["seed"]
    if len(args.runs) == 1:
        row = read_rows(args.runs[0])[args.episode]
        with Server(args.simulator, args.env) as server:
            check, _ = fly_again(server, args.env, seed, args.episode,
                                 actions_of(args.runs[0], row, len(server.facts["action"][0])))
        print(f"episode {args.episode}: {'the same checksum' if check == row['checksum'] else 'ANOTHER checksum'}")
        return int(check != row["checksum"])
    if [x["simulator"] for x in about] != ["bluesky", "port"] or any(x["seed"] != seed or x["env"] != args.env for x in about):
        raise SystemExit("Give two complete runs of the same environment and seed: BlueSky first, then the port.")
    result = compare(*args.runs, args.env, seed)
    result.update(seed=seed, env=args.env, weights_equal=about[0]["weights_end"] == about[1]["weights_end"])
    name = args.runs[0].name.replace("_bluesky", "")
    write_json(ROOT / "results" / f"{name}_pair.json", result)
    print(json.dumps(result, indent=1))
    return int(result["words"] != "same")


if __name__ == "__main__":
    sys.exit(main())
