"""Run one user script in BlueSky Gym and in hijax-bluesky. Only its import lines differ (plan step P6).

    uv run python scripts/compare_user_script.py

The script (``USER_SCRIPT``) is written as for BlueSky Gym. Each simulator runs it with its own Python. It
prints one line per episode: the decisions, the end flags, the total reward and the last observation.
The comparison demands the same scenario (first observation), the same decisions, end flags and counters, and prints the
largest difference of the other numbers. Exit code 1 for a difference above the limit, and also if a
difference of ``KNOWN`` does not occur.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REFERENCE = Path.home() / "PycharmProjects" / "bluesky-gym"
LIMIT = 2e-11                      # the limit of the wrapper tests (decision D31)
# The single-agent competition has its own approved limits (``SA_OBS_LIMIT`` in ``tests/test_gym.py``, 2026-12-03).
# This is the largest of them, for the speed and the track of an intruder.
COMPETITION_LIMIT = 2e-10
# The first episode is cut by the step limit. BlueSky Gym then keeps the old aircraft, also after
# ``reset(seed=22)``, so its second episode starts at another position (decision D6).
KNOWN = ("PlanWaypointEnv-v0 seed 22",)
IMPORTS = {
    "import bluesky_gym\n": "import hijax_bluesky.gym as bluesky_gym\n",
    "import bluesky_gym.envs\n": "import hijax_bluesky.gym.envs\n",
    "from bluesky_zoo import competition_v0, sector_cr_v0\n":
        "from hijax_bluesky.zoo import competition_v0, sector_cr_v0\n",
}
USER_SCRIPT = '''
import json
import random
import sys

import gymnasium as gym
import numpy as np

import bluesky_gym
import bluesky_gym.envs
from bluesky_zoo import competition_v0, sector_cr_v0

bluesky_gym.register_envs()


def numbers(value):
    if isinstance(value, dict):
        return [x for v in value.values() for x in numbers(v)]
    return np.asarray(value, dtype=float).ravel().tolist()


def report(name, first, steps, flags, total, last, info):
    print("RESULT " + json.dumps([name, first, steps, flags, [float(total)] + last, numbers(info)]))


if sys.argv[1] == "zoo":
    for name, env in (("competition", competition_v0.parallel_env(n_agents=6, episode_time_limit=900.0)),
                      ("sector_cr", sector_cr_v0.SectorCR(n_agents=8))):
        random.seed(21)
        np.random.seed(21)
        obs, infos = env.reset(seed=21)
        rng, first, total, steps = np.random.default_rng(2), numbers(obs), 0.0, 0
        while env.agents:
            obs, rewards, terminations, truncations, infos = env.step(
                {agent: 0.2 * rng.uniform(-1, 1, 2) for agent in env.agents})
            total, steps = total + sum(rewards.values()), steps + 1
        report(name, first, steps, [list(map(bool, terminations.values())), list(map(bool, truncations.values()))],
               total, numbers(obs), infos)
else:
    env = gym.make(sys.argv[1])
    for seed in (21, 22):
        random.seed(seed)
        np.random.seed(seed)
        obs, info = env.reset(seed=seed)
        rng, first, total, steps, done = np.random.default_rng(seed), numbers(obs), 0.0, 0, False
        while not done:
            action = rng.uniform(-1, 1, env.action_space.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            total, steps, done = total + reward, steps + 1, terminated or truncated
        report(f"{sys.argv[1]} seed {seed}", first, steps, [bool(terminated), bool(truncated)], total, numbers(obs), info)
    env.close()
'''
GROUPS = ("DescentEnv-v0", "PlanWaypointEnv-v0", "HorizontalCREnv-v0", "VerticalCREnv-v0", "SectorCREnv-v0",
          "StaticObstacleEnv-v0", "MergeEnv-v0", "CompetitionEnv-v0", "zoo")


def run(python, text, cwd):
    """Run the script for each group, one process after the other. Give the results in order."""
    path = Path(cwd) / "user_script.py"
    path.write_text(text)
    out = []
    for group in GROUPS:
        done = subprocess.run([str(python), str(path), group], cwd=cwd, text=True, capture_output=True,
                              env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": str(REFERENCE)
                                   if python != sys.executable else "", "JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"{python} {group}\n{done.stderr[-3000:]}")
        out += [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    return out


def main():
    from concurrent.futures import ThreadPoolExecutor
    changed = USER_SCRIPT
    for old, new in IMPORTS.items():
        assert changed.count(old) == 1
        changed = changed.replace(old, new)
    lines = [i for i, (a, b) in enumerate(zip(USER_SCRIPT.splitlines(), changed.splitlines())) if a != b]
    print(f"{len(USER_SCRIPT.splitlines())} lines, {len(lines)} changed (import lines)")
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, ThreadPoolExecutor(2) as pool:
        jobs = (pool.submit(run, REFERENCE / ".venv/bin/python", USER_SCRIPT, a),
                pool.submit(run, sys.executable, changed, b))
        reference, mine = (job.result() for job in jobs)
    bad = len(reference) != len(mine)
    for r, m in zip(reference, mine):
        name, first, steps, flags, values, info = r
        size = len(first) == len(m[1]) and len(values) == len(m[4]) and len(info) == len(m[5])
        diff = lambda x, y: float(np.nanmax(np.abs(np.array(x) - np.array(y)), initial=0.0)) if size else np.inf
        worst = max(diff(first, m[1]), diff(values, m[4]), diff(info, m[5]))
        limit = COMPETITION_LIMIT if name.startswith("CompetitionEnv") else LIMIT
        ok = name == m[0] and steps == m[2] and flags == m[3] and worst <= limit
        text = "ok" if ok else "FAILED"
        if name in KNOWN:
            ok, text = worst > 1e-3, "known difference (D6)" if worst > 1e-3 else "FAILED: the known difference is gone"
        bad |= not ok
        print(f"{name:32s} decisions {steps:4d} / {m[2]:4d}  flags {'equal' if flags == m[3] else 'DIFFERENT'}  "
              f"total reward {values[0]:12.6f} / {m[4][0]:12.6f}  largest difference {worst:.1e}  {text}")
    print("FAILED" if bad else f"{len(mine) - len(KNOWN)} episodes agree, {len(KNOWN)} known difference")
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
