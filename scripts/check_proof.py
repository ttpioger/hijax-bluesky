"""The controls of the proof of training that need BlueSky (plan P8, section 4, point 3). Run it before the first real training.

    .venv/bin/python scripts/check_proof.py

Short trainings with learning on, seed 1: descent 4,096 steps, merge 5,000 steps (100 finished episodes or more). It checks:

- pair: rule 1 (``check_pair.py``) says "same", and the weights are equal (D85). The number of different episodes is reported;
- again: the same training a second time gives the same checksums and weights;
- other seed: another seed gives other checksums (else the first two say nothing);
- fly again: episode 100, flown again from the stored actions, gives its stored checksum in both simulators;
- late error: the port of the first 30 episodes, then an altered one. A harmless early difference (O29) must not hide it (D84);
- altered port: a copy of ``src`` with ONE changed constant, or with a wrong counter in ``info`` only, must be found.

Output: ``results/p8_controls.json``, exit code 1 if a control fails. The trainings are in a temporary folder.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_pair import actions_of, compare, fly_again
from env_client import PYTHONS, ROOT, Server, processor, read_rows, write_json
from env_server import code_checksum

STEPS = {"DescentEnv-v0": 4096, "MergeEnv-v0": 5000}
EPISODE = 99                     # the 100th episode
ALTERED = {  # name: (environment, file, old text, new text)
    "merge, intrusion distance 4.1 NM": ("MergeEnv-v0", "merge.py", "INTRUSION_DISTANCE = 4.0 ", "INTRUSION_DISTANCE = 4.1 "),
    "merge, wrong counter in info only": ("MergeEnv-v0", "merge.py", "total_intrusions=state.total_intrusions + intrusions",
                                          "total_intrusions=state.total_intrusions + 2 * intrusions"),
    # from the 31st scenario on, the ownship starts 0.01 m/s faster
    "merge, late error from episode 31 on": ("MergeEnv-v0", "merge.py", "gen.new_aircraft(np_rng)  # Traffic.cre's ADSB draw",
        "gen.new_aircraft(np_rng); globals().setdefault('LATE', []).append(0); "
        "rows[0] = (*rows[0][:3], AC_SPD + 0.01 * (len(LATE) > 30))"),
    "descent, vertical speed scale 12.6": ("DescentEnv-v0", "vertical.py", "ACTION_2_MS = 12.5 ", "ACTION_2_MS = 12.6 "),
}


def altered_copy(folder, file, old, new):
    """Copy ``src`` with one changed place. Give the folder for the module path."""
    shutil.copytree(ROOT / "src", folder, ignore=shutil.ignore_patterns("__pycache__"))
    path = folder / "hijax_bluesky" / "tasks" / file
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"{file}: {old!r} is there {text.count(old)} times")
    path.write_text(text.replace(old, new))
    return folder


def train(out, name, env, simulator, seed=1, path=None):
    command = [PYTHONS["bluesky"], str(ROOT / "scripts/train_pair.py"), "--env", env, "--simulator", simulator, "--seed", str(seed),
               "--steps", str(STEPS[env]), "--name", name, "--out", str(out)] + (["--path", str(path)] if path else [])
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{name}: {done.stderr[-3000:]}")
    return json.loads((out / "results" / f"{name}_summary.json").read_text())


def flown_again(out, name, env, simulator):
    row = read_rows(out / "runs" / name)[EPISODE]
    with Server(simulator, env) as server:
        check, _ = fly_again(server, env, 1, EPISODE, actions_of(out / "runs" / name, row, len(server.facts["action"][0])))
    return check == row["checksum"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    begin, checks, details = time.perf_counter(), {}, {}
    with tempfile.TemporaryDirectory() as out, ThreadPoolExecutor(args.workers) as pool:
        out = Path(out)
        paths = {name: altered_copy(out / f"src{i}", *change[1:]) for i, (name, change) in enumerate(ALTERED.items())}
        jobs = {}                                              # the longest first
        for simulator, kind, seed in (("bluesky", "bluesky", 1), ("port", "port", 1), ("port", "again", 1), ("port", "seed 2", 2)):
            for env in ("MergeEnv-v0", "DescentEnv-v0"):
                name = f"{env} {kind}"
                jobs[name] = pool.submit(train, out, name, env, simulator, seed)
        for name, (env, *_) in ALTERED.items():
            jobs[name] = pool.submit(train, out, name, env, "port", 1, paths[name])
        summaries = {name: job.result() for name, job in jobs.items()}
        rows = lambda name: read_rows(out / "runs" / name)
        again = {}
        for env in STEPS:
            for simulator in ("bluesky", "port"):
                again[f"{env}: episode {EPISODE + 1} flown again, {simulator}"] = pool.submit(
                    flown_again, out, f"{env} {simulator}", env, simulator)
        pairs = {env: pool.submit(compare, out / "runs" / f"{env} bluesky", out / "runs" / f"{env} port", env, 1) for env in STEPS}
        wrong = {name: pool.submit(compare, out / "runs" / f"{env} bluesky", out / "runs" / name, env, 1, paths=(None, paths[name]))
                 for name, (env, *_) in ALTERED.items()}
        for env in STEPS:
            a, b, c, d = (summaries[f"{env} {kind}"] for kind in ("bluesky", "port", "again", "seed 2"))
            result = pairs[env].result()
            details[env] = {"pair": result, "episodes": a["episodes_finished"], "steps": a["steps_done"],
                            "ms_per_step_with_other_work": {"bluesky": 1e3 * a["seconds"]["per_step"], "port": 1e3 * b["seconds"]["per_step"]}}
            checks[f"{env}: 100 episodes or more"] = a["episodes_finished"] >= 100
            checks[f"{env}: the weights changed"] = a["weights_start"] != a["weights_end"]
            checks[f"{env}: pair, rule 1 says same"] = result["words"] == "same"
            checks[f"{env}: pair, equal weights"] = a["weights_end"] == b["weights_end"]
            checks[f"{env}: same training two times"] = (b["weights_end"] == c["weights_end"]
                                                         and b["episodes_checksum"] == c["episodes_checksum"])
            checks[f"{env}: another seed is different"] = (d["weights_end"] != b["weights_end"]
                                                           and rows(f"{env} seed 2")[0]["checksum"] != rows(f"{env} port")[0]["checksum"])
        checks.update({name: job.result() for name, job in again.items()})
        for name, job in wrong.items():
            result = job.result()
            code = summaries[name]["server"]["code"]
            details[name] = result
            bad = next(r for r in result["explained_episodes"] if not r["ok"])
            checks[f"altered port found: {name}"] = (result["words"] == "error in the port" and code != code_checksum([ROOT / "src/hijax_bluesky"]))
            if "late" in name:
                checks["the late error is found in episode 31, after a harmless difference"] = (
                    bad["episode"] == 30 and result["explained_episodes"][0]["ok"])
            print(f"{name}: error in episode {bad['episode'] + 1}, decision {bad['wrong_decision']}")
    cpu, avx512 = processor()
    write_json(ROOT / "results/p8_controls.json", {
        "checks": checks, "details": details, "code": code_checksum([ROOT / "src/hijax_bluesky"]), "processor": cpu, "avx512": avx512,
        "date": time.strftime("%Y-%m-%d %H:%M"), "seconds": time.perf_counter() - begin})
    for name, ok in checks.items():
        print(f"{'ok    ' if ok else 'FAILED'} {name}")
    print(f"{sum(checks.values())} of {len(checks)} controls passed, {time.perf_counter() - begin:.0f} s")
    return int(not all(checks.values()))


if __name__ == "__main__":
    sys.exit(main())
