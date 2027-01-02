"""The success rules of the proof of training (D76, D77, D84), applied to files. No number is typed by hand. (step P8)

    python scripts/judge_training.py steps --env DescentEnv-v0 --flights results/<pilot>_flights.npz ...
    python scripts/judge_training.py proof --env DescentEnv-v0 --seeds 2000 2001 2002 2003 2004

``steps``: the number of training steps N from the pilot (D77). One file per pilot seed, or one file for all. Each holds the
saved models (``<run>/step_<n>``) and the two reference lines, flown on the same scenarios by ``swap_test.py``.

``proof``: rules 1 to 5. It reads these files of ``results/`` (``<env>`` is ``descent`` or ``merge``, ``s`` a seed):

- ``p8_<env>_seed<s>_pair.json`` (``check_pair.py``);
- ``p8_<env>_swap_<simulator>_flights.npz`` (``swap_test.py``, seeds 0 to 999): the models ``p8_<env>_<trained in>_seed<s>/final``
  of both simulators, and the policies ``none`` and ``random``, flown in ``<simulator>``;
- ``p8_<env>_g4_flights.npz``: the model of seed 2000 trained in BlueSky, flown with ``--in-process`` in the venv of the port.

Output: ``results/p8_<env>_steps.json`` or ``results/p8_<env>_proof.json``, and the text. The functions ``rule_...`` take arrays only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from env_client import ROOT, write_json
from swap_test import load

T95 = {5: 2.7764451051977934, 10: 2.262157162798205}      # two-sided 95 % point of Student's t with n - 1 degrees of freedom
LEARNING_MARGIN = 0.10           # of the gap, rule 3
EQUAL_FLIGHTS, FLIGHTS = 990, 1000                         # rule 4
SWAP_MARGIN = 0.01               # of the gap, rule 4
PILOT_TEST = (2200, 200)         # first seed and number of flights, D77
STEPS_TOLERANCE = 0.05           # of (last test minus best reference line), D77


NO_GAP = "not used: BlueSky did not learn. The settings do not fit; this is no result about the port"


def interval(values):
    """Give the mean and the 95 % t interval over the seeds (5 or 10)."""
    values = np.asarray(values, float)
    half = T95[len(values)] * values.std(ddof=1) / len(values) ** 0.5
    return values.mean(), values.mean() - half, values.mean() + half


def rule_2(returns, references):
    """Did it learn? returns: mean return of each model. references: the returns of the two reference lines."""
    mean, low, high = interval(returns)
    return {"mean": mean, "std": float(np.std(returns, ddof=1)), "interval": [low, high], "best_reference": max(references),
            "words": "learned" if low > max(references) else "not learned"}


def rule_3(bluesky, port, gap):
    """Is the learning equal? Mean returns per pair, each model in its own simulator. gap: BlueSky minus the best reference line."""
    mean, low, high = interval(np.asarray(port, float) - np.asarray(bluesky, float))
    margin = LEARNING_MARGIN * gap
    if gap <= 0:
        words = NO_GAP
    elif -margin <= low and high <= margin:
        words = "same"
    elif low > margin or high < -margin:
        words = "not the same"
    else:
        words = "not decided: extend to 10 pairs (D78)" if len(bluesky) == 5 else "not decided"
    return {"difference": mean, "interval": [low, high], "margin": margin, "pairs": len(bluesky), "words": words}


def rule_4(one, other, gap):
    """Does a model fly the same in both simulators? one, other: its flights (``swap_test.load``) on the same scenarios.

    Without a gap (BlueSky did not learn) the margin of the mean return does not exist, and the rule gives no answer.
    """
    if len(one["decisions"]) != FLIGHTS or len(other["decisions"]) != FLIGHTS:
        raise ValueError(f"Rule 4 needs {FLIGHTS} flights.")
    equal = ((one["decisions"] == other["decisions"]) & (one["end"] == other["end"]).all(axis=1)
             & (one["counters"] == other["counters"]).all(axis=1))
    length = max(one["crc"].shape[1], other["crc"].shape[1])
    a, b = (np.pad(f["crc"], ((0, 0), (0, length - f["crc"].shape[1]))) for f in (one, other))
    first = [{"seed": int(k), "first_different_decision": int(np.argmax(a[k] != b[k])) + 1 if (a[k] != b[k]).any() else None}
             for k in np.flatnonzero(~equal)]
    change = float(abs(one["return"].mean() - other["return"].mean()))
    ok = equal.sum() >= EQUAL_FLIGHTS and change <= SWAP_MARGIN * gap
    return {"equal_flights": int(equal.sum()), "flights_with_equal_float32_values": int((a == b).all(axis=1).sum()),
            "difference_of_mean_return": change, "margin": SWAP_MARGIN * gap, "other_flights": first,
            "words": NO_GAP if gap <= 0 else "same" if ok else "not the same"}


def rule_steps(steps, tests, best_reference):
    """Give the smallest N of one pilot seed (D77). tests: ``[saved model, flight]`` returns, in the order of ``steps``."""
    tests = np.asarray(tests, float)
    means, last = tests.mean(axis=1), tests[-1]
    if means[-1] <= best_reference:
        return {"N": None, "means": means.tolist(), "words": "stop: this seed does not beat the best reference line"}
    error = (last - tests).std(axis=1, ddof=1) / tests.shape[1] ** 0.5
    tolerance = np.maximum(STEPS_TOLERANCE * (means[-1] - best_reference), 2 * error)
    bad = np.flatnonzero(means < means[-1] - tolerance)
    return {"N": int(steps[bad[-1] + 1 if len(bad) else 0]), "means": means.tolist(), "tolerance": tolerance.tolist(), "words": "ok"}


def judge_steps(env_id, files):
    """Give N for the pilot: the largest of its seeds."""
    seeds, loaded = {}, [load(file) for file in files]
    settings = {tuple(about[k] for k in ("env", "simulator", "first_seed", "flights")) for _, about in loaded}
    if len(settings) != 1 or settings != {(env_id, "port", *PILOT_TEST)}:
        raise SystemExit(f"The pilot files are not the tests of D77 (the port, seeds 2200 to 2399): {sorted(settings)}")
    for flights, about in loaded:
        best = max(flights["none"]["return"].mean(), flights["random"]["return"].mean())
        for name, f in flights.items():
            if "/step_" in name:
                run, step = name.split("/step_")
                seeds.setdefault(run, [about, best, {}])[2][int(step)] = f["return"]
    out = {}
    for run, (_, best, tests) in sorted(seeds.items()):
        steps = sorted(tests)
        if steps != list(range(steps[0], steps[-1] + 1, steps[0])):
            raise SystemExit(f"{run}: a saved model is missing: {steps}")
        out[run] = {"best_reference": best, "steps": steps, **rule_steps(steps, [tests[s] for s in steps], best)}
    found = [v["N"] for v in out.values()]
    return {"N": None if None in found else max(found), "pilot_seeds": out}


def judge_proof(env, seeds, results):
    """Apply rules 1 to 5 to the files."""
    name = lambda simulator, seed: f"p8_{env}_{simulator}_seed{seed}/final"
    flown, about = {}, {}
    for s in ("bluesky", "port"):
        flown[s], about[s] = load(results / f"p8_{env}_swap_{s}_flights.npz")
        if about[s]["simulator"] != s or about[s]["first_seed"] != 0:
            raise SystemExit(f"The swap file of {s} is not the test with seeds 0 to 999: {about[s]}")
    if about["bluesky"]["processor"] != about["port"]["processor"]:
        raise SystemExit("The two swap files come from two machines. The test needs one machine.")
    mean = lambda s, policy: float(flown[s][policy]["return"].mean())
    returns = {s: [mean(s, name(s, seed)) for seed in seeds] for s in flown}
    lines = {s: {p: mean(s, p) for p in ("none", "random")} for s in flown}
    gap = float(np.mean(returns["bluesky"])) - max(lines["bluesky"].values())
    pairs = {seed: json.loads((results / f"p8_{env}_seed{seed}_pair.json").read_text()) for seed in seeds}
    learned = {s: rule_2(returns[s], lines[s].values()) for s in returns}
    swap = {f"{s} seed {seed}": rule_4(flown["bluesky"][name(s, seed)], flown["port"][name(s, seed)], gap)
            for s in returns for seed in seeds}
    g4, about_g4 = load(results / f"p8_{env}_g4_flights.npz")
    if not about_g4["in_process"] or about_g4["simulator"] != "port" or about_g4["first_seed"] != 0:
        raise SystemExit("The G4 file is not from --in-process in the port with seeds 0 to 999.")
    if about_g4["processor"] != about["bluesky"]["processor"]:
        raise SystemExit("The G4 file comes from another machine than the swap files. The test needs one machine.")
    g4 = rule_4(flown["bluesky"][name("bluesky", 2000)], g4[name("bluesky", 2000)], gap)
    out = {
        "env": env, "seeds": list(seeds), "mean_return_per_seed": returns, "reference_lines": lines, "gap": gap,
        "equal_weights_of_pairs": {k: v["weights_equal"] for k, v in pairs.items()},
        "rule_1": {k: {k2: v[k2] for k2 in ("words", "compared_decisions", "actions_differ_from_decision", "first_difference")} for k, v in pairs.items()},
        "rule_2": learned,
        "rule_3": rule_3(returns["bluesky"], returns["port"], gap) if learned["bluesky"]["words"] == "learned"
        else {"words": NO_GAP},
        "rule_4": swap, "rule_5": {**g4, "words": {"same": "reached", "not the same": "not reached"}.get(g4["words"], g4["words"])},
    }
    out["words"] = {
        "rule 1, same numbers": "same" if all(v["words"] == "same" for v in pairs.values()) else "error in the port",
        "rule 2, BlueSky": learned["bluesky"]["words"], "rule 2, port": learned["port"]["words"],
        "rule 3, equal learning": out["rule_3"]["words"],
        "rule 4, swap test": NO_GAP if gap <= 0 else "same" if all(v["words"] == "same" for v in swap.values()) else "not the same",
        "rule 5, G4": out["rule_5"]["words"]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("steps", "proof"))
    parser.add_argument("--env", required=True, choices=("DescentEnv-v0", "MergeEnv-v0"))
    parser.add_argument("--flights", nargs="+", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    env = args.env.split("Env")[0].lower()
    if args.what == "steps":
        out = judge_steps(args.env, args.flights)
        print(f"{args.env}: N = {out['N']}")
        for run, v in out["pilot_seeds"].items():
            print(f"  {run}: N {v['N']}, last test {v['means'][-1]:.3f}, best reference line {v['best_reference']:.3f}, {v['words']}")
    else:
        if len(args.seeds) not in T95:
            raise SystemExit("Give 5 seeds, or 10 after the extension (D78).")
        out = judge_proof(env, args.seeds, args.results)
        for rule, words in out["words"].items():
            print(f"{args.env}, {rule}: {words}")
    write_json(args.results / f"p8_{env}_{args.what}.json", out)


if __name__ == "__main__":
    main()
