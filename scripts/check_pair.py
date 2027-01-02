"""Rule 1 of the proof (D76): do both simulators give the learner the same numbers? (step P8)

    .venv/bin/python scripts/check_pair.py runs/p8_merge_bluesky_seed2000 runs/p8_merge_port_seed2000 --env MergeEnv-v0
    .venv/bin/python scripts/check_pair.py runs/p8_merge_port_seed2000 --env MergeEnv-v0 --simulator port --episode 99

Two runs: compares the checksums, episode by episode. The first different episode is flown again in both simulators with the
stored actions. Its first different decision must come from float64 differences within the approved limits of the tests
(``STEP_LIMIT``, read from ``tests/``, not copied), with equal end flags and counters. Output: ``results/<name>_pair.json``.

One run: flies an episode again and compares its checksum with the stored one.

To reach episode k, the server does k resets with one update after each (``skip`` in ``env_server.py``).
Run it with the Python of the port: the limits are in the tests.
"""

import argparse
import sys
from itertools import zip_longest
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


def explain(env_id, one, other, limits):
    """Find the first decision of an episode that differs for the learner, and judge it. Decision 0 is the reset."""
    for k, (a, b) in enumerate(zip_longest(one, other)):
        if a is None or b is None:
            return {"decision": k, "ok": False, "reason": "one flight is longer"}
        if k == 0:
            same, ends = float32_bytes(a[0]) == float32_bytes(b[0]), True
        else:
            ca, cb = (list(split_info(env_id, v[4])[0].values()) for v in (a, b))
            same = decision_bytes(*a[:4], ca) == decision_bytes(*b[:4], cb)
            ends = a[2:4] == b[2:4] and ca == cb
        if not same:
            found = differences(env_id, a[:2], b[:2])
            over = {n: v for n, v in found.items() if not v <= limits.get(n, 0.0)}
            return {"decision": k, "ok": ends and not over, "end_flags_and_counters_equal": ends, "differences": found,
                    "limits": {n: limits.get(n, 0.0) for n in found}, "over_the_limit": over}
    return {"decision": None, "ok": False, "reason": "the episode is equal when flown again: the stored difference is not explained"}


def compare(first, second, env_id, seed, pythons=(None, None), simulators=("bluesky", "port"), paths=(None, None)):
    """Judge rule 1 for two run folders."""
    a, b = read_rows(first), read_rows(second)
    others = [k for k in a[0] if k not in CHECKED + ("return",)]
    worst = {k: 0.0 for k in ("return", *others)}
    limits, info_limit = limits_of_the_tests(env_id)
    equal = 0
    for x, y in zip(a, b):
        if any(x[k] != y[k] for k in CHECKED):
            break
        equal += 1
        for k in worst:
            worst[k] = max(worst[k], abs(float(x[k]) - float(y[k])))
    other = sum(x["checksum"] != y["checksum"] for x, y in zip(a, b))
    out = {"episodes": [len(a), len(b)], "equal_episodes": equal, "different_episodes_in_total": other, "equal_decisions": sum(int(r["decisions"]) for r in a[:equal]),
           "largest_difference_of_info_in_equal_episodes": worst, "info_limit": info_limit}
    info_ok = all(v <= info_limit for v in worst.values())
    if equal == len(a) == len(b):
        return {**out, "words": "same" if info_ok else "error in the port", "first_difference": None}
    if equal == min(len(a), len(b)):
        return {**out, "words": "error in the port", "first_difference": "one training has more episodes"}
    flights, checksums = [], []
    for simulator, python, path in zip(simulators, pythons, paths):
        with Server(simulator, env_id, python, path=path) as server:
            size = len(server.facts["action"][0])
            # the actions are equal up to the first different decision, so those of the first run serve both
            check, decisions = fly_again(server, env_id, seed, equal, actions_of(first, a[equal], size))
        flights.append(decisions)
        checksums.append(check)
    found = explain(env_id, *flights, limits)
    found.update(episode=equal, decision_of_the_training=int(a[equal]["first_decision"]) + (found["decision"] or 0),
                 flown_again_as_stored=checksums[0] == a[equal]["checksum"])
    ok = found["ok"] and found["flown_again_as_stored"] and info_ok
    return {**out, "words": "same" if ok else "error in the port", "first_difference": found}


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
