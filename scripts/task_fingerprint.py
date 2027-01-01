"""Strict change check of the tasks: does a code change move any bit of a task that exists already?

``scripts/fingerprint.py`` checks the flight of the competition environment, and
``scripts/wrapper_fingerprint.py`` its wrappers. This script checks the task interface
(``hijax_bluesky.tasks``) for the ten task configurations (merge was added on 2026-12-30, descent
and vertical_cr before plan step P6), and the generic wrappers on the BlueSky Gym tasks.
Seeds and actions are fixed. Float64.

The single wrappers get their scenario from this script (``own_scenarios``), not from their own seed
rule. So a change of the seed rule (P6, decision D35) does not hide another change.

    uv run python scripts/task_fingerprint.py --record new.npz
    # the same script on the files of an older commit:
    mkdir /tmp/old && git archive <commit> src | tar -x -C /tmp/old
    PYTHONPATH=/tmp/old/src uv run python scripts/task_fingerprint.py --record old.npz
    uv run python scripts/task_fingerprint.py --compare old.npz new.npz

Per task configuration the record holds:

- the scenario of the generator, from a seed and from a ``numpy.random.Generator`` (the competition
  generator takes no seed: two generators);
- the complete state, the observation, the reward, the end flags, the info and ``active`` after the
  reset and after each decision, with ``jit`` and in plain JAX;
- the program: the text of the jaxpr of ``reset``, ``step``, ``active`` and of the batch functions,
  and the exact value of each constant in it (the text rounds the numbers).

Per BlueSky Gym task (with a short step limit, so episodes end and start again): all outputs of
``TaskEnv`` or ``TaskParallelEnv`` (with the agent sets), ``TaskVectorEnv``, ``TaskSB3VecEnv`` or
``TaskZooSB3VecEnv`` (flat and dict), and the batch functions with their state and random keys.

The comparison is strict: another byte, type or shape, or an array that is in one file only, is a
failure (exit code 1). It is a check for one machine and one JAX version.
"""

import argparse
import dataclasses
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TASKS = ("competition_sa", "competition_ma", "plan_waypoint", "static_obstacle", "sector_cr",
         "sector_cr_ma", "horizontal_cr", "merge", "descent", "vertical_cr")
GYM_TASKS = TASKS[2:]
JIT_DECISIONS = 40
PLAIN_DECISIONS = 3
WRAPPER_DECISIONS = 14
WRAPPER_MAX_STEPS = 5


# --------------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------------
def strict_differences(a, b):
    """Give the list of differences of two ``{name: array}``: other bytes, types, shapes or names."""
    out = [f"{name}: only in the first file" for name in sorted(set(a) - set(b))]
    out += [f"{name}: only in the second file" for name in sorted(set(b) - set(a))]
    for name in sorted(set(a) & set(b)):
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.dtype != y.dtype or x.shape != y.shape:
            out.append(f"{name}: {x.dtype}{list(x.shape)} and {y.dtype}{list(y.shape)}")
        elif x.tobytes() != y.tobytes():
            n = int(np.sum(x != y)) if x.dtype.kind in "fiub" else 1
            size = (f", largest absolute difference {np.nanmax(np.abs(x.astype(float) - y.astype(float))):.3e}"
                    if x.dtype.kind in "fiub" and x.size else "")
            out.append(f"{name}: other bytes ({n} values not equal{size})")
    return out


def read(path):
    with np.load(path) as d:
        arrays = {k: d[k] for k in d.files}
    return arrays, str(arrays.pop("_info"))


def compare(path_a, path_b):
    (a, info_a), (b, info_b) = read(path_a), read(path_b)
    print("A:", info_a)
    print("B:", info_b)
    if not a or not b:
        print("FAILED: a file has no arrays")
        return False
    out = strict_differences(a, b)
    groups = {}
    for name in set(a) | set(b):
        groups.setdefault("/".join(name.split("/")[:2]), [0, 0])[0] += 1
    for line in out:
        groups["/".join(line.split(":")[0].split("/")[:2])][1] += 1
    for name, (total, bad) in sorted(groups.items()):
        print(f"{name:40s} {total:6d} arrays, {bad} different")
    for line in out[:40]:
        print("   ", line)
    print(f"total: {len(a)} and {len(b)} arrays, {len(out)} differences")
    return not out


# --------------------------------------------------------------------------
# record
# --------------------------------------------------------------------------
def make_tasks():
    from hijax_bluesky.scenario_gen import agent_callsigns
    from hijax_bluesky.tasks.competition import make_task
    from hijax_bluesky.tasks.horizontal_cr import HorizontalCRTask
    from hijax_bluesky.tasks.merge import MergeTask
    from hijax_bluesky.tasks.plan_waypoint import PlanWaypointTask
    from hijax_bluesky.tasks.sector_cr import SectorCRTask, SectorCRZooTask
    from hijax_bluesky.tasks.static_obstacle import StaticObstacleTask
    from hijax_bluesky.tasks.vertical import DescentTask, VerticalCRTask
    return dict(zip(TASKS, (
        make_task("sa", 11), make_task("ma", 10, agents=agent_callsigns(10)), PlanWaypointTask(),
        StaticObstacleTask(), SectorCRTask(), SectorCRZooTask(), HorizontalCRTask(),
        MergeTask(), DescentTask(), VerticalCRTask()), strict=True))


class Store:
    """Collects ``{name: array}`` from nested results."""

    def __init__(self):
        self.data = {}

    def put(self, name, value):
        import jax
        if isinstance(value, dict):
            self.data[f"{name}/_keys"] = np.array([str(k) for k in value], dtype=str)   # the key order
            for k, v in value.items():
                self.put(f"{name}/{k}", v)
        elif hasattr(value, "_fields"):
            for k in value._fields:
                self.put(f"{name}/{k}", getattr(value, k))
        elif isinstance(value, (tuple, list)):
            self.data[f"{name}/_len"] = np.array(len(value))
            for i, v in enumerate(value):
                self.put(f"{name}/{i}", v)
        elif value is None:
            self.data[f"{name}/_none"] = np.array(True)
        elif isinstance(value, jax.Array) and jax.numpy.issubdtype(value.dtype, jax.dtypes.prng_key):
            self.data[name] = np.asarray(jax.random.key_data(value))
        else:
            arr = np.asarray(value)
            if arr.dtype == object:
                for i, v in enumerate(arr):
                    self.put(f"{name}/{i}", v)
                return
            if name in self.data:
                raise RuntimeError(f"two arrays with the name {name}")
            self.data[name] = np.array(arr)              # a copy


def program(fn, *args):
    """Give the jaxpr text with no memory addresses, and the values of its constants in order."""
    import jax
    from jax.extend.core import Literal
    closed = jax.make_jaxpr(fn)(*args)
    values = [np.asarray(c) for c in closed.consts]

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            values.extend(np.asarray(v.val) for v in eqn.invars if isinstance(v, Literal))
            for param in eqn.params.values():
                for sub in param if isinstance(param, (tuple, list)) else (param,):
                    if hasattr(sub, "jaxpr"):                       # a closed jaxpr
                        values.extend(np.asarray(c) for c in sub.consts)
                        sub = sub.jaxpr
                    if hasattr(sub, "eqns"):
                        walk(sub)
        values.extend(np.asarray(v.val) for v in jaxpr.outvars if isinstance(v, Literal))

    walk(closed.jaxpr)
    parts = [f"{v.dtype}{list(v.shape)}:{v.tobytes().hex()}" for v in values]
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(closed))  # JAX may colour a terminal
    return {"text": re.sub(r"0x[0-9a-f]+", "0x", text), "n_constants": len(parts),
            "constants": "\n".join(parts)}


def record_task(name):
    import jax
    from hijax_bluesky.tasks import base
    task, out = make_tasks()[name], Store()
    first = np.random.default_rng(5) if name.startswith("competition") else 0
    scenarios = {"seed": task.generate(first), "generator": task.generate(np.random.default_rng(7))}
    shape = (task.n_slots,) + tuple(task.action_spec[2])
    for source, scenario in scenarios.items():
        out.put(f"{name}/scenario_{source}", scenario)
        for mode, n in (("jit", JIT_DECISIONS), ("plain", PLAIN_DECISIONS)):
            wrap = jax.jit if mode == "jit" else (lambda f: f)
            reset, step, active = wrap(task.reset), wrap(task.step), wrap(task.active)
            rng = np.random.default_rng(11)
            state, obs, info = reset(scenario)
            out.put(f"{name}/{mode}/{source}/reset", {"state": state, "obs": obs, "info": info,
                                                      "active": active(state)})
            for t in range(n):
                state, step_out = step(state, scenario, rng.uniform(-1, 1, shape))
                out.put(f"{name}/{mode}/{source}/{t}", {"state": state, "step": step_out,
                                                        "active": active(state)})
                if bool(step_out.done):
                    break
    scenario, action = scenarios["seed"], np.zeros(shape)
    state = task.reset(scenario)[0]
    pool = base.stack(scenarios.values()) if name in GYM_TASKS else task.make_pool(2, np.random.default_rng(1))
    keys = jax.random.split(jax.random.key(3), 2)
    bstate = base.batch_reset(task, keys, pool)[0]
    out.put(f"{name}/program", {
        "reset": program(task.reset, scenario), "step": program(task.step, state, scenario, action),
        "active": program(task.active, state),
        "batch_reset": program(lambda k, p: base.batch_reset(task, k, p), keys, pool),
        "batch_step": program(lambda b, p, a: base.batch_step(task, b, p, a), bstate, pool,
                              np.zeros((2,) + shape))})
    return out.data


def own_scenarios(env):
    """Give the wrapper the scenarios of one NumPy generator (seed 31), at each reset."""
    rng = np.random.default_rng(31)
    env._new_scenario = lambda: env.task.generate(rng)
    return env


def record_wrappers(name):
    import jax
    from hijax_bluesky.extras.gymnasium_env import TaskEnv
    from hijax_bluesky.extras.sb3_env import TaskSB3VecEnv, TaskZooSB3VecEnv
    from hijax_bluesky.extras.vector_env import TaskVectorEnv
    from hijax_bluesky.extras.zoo import TaskParallelEnv
    from hijax_bluesky.tasks import base
    task = dataclasses.replace(make_tasks()[name], max_steps=WRAPPER_MAX_STEPS)
    out, rng, shape = Store(), np.random.default_rng(13), tuple(task.action_spec[2])
    multi, n_agents = len(task.agents) > 1, len(task.agents)
    group = f"{name}/wrappers"

    env = own_scenarios((TaskParallelEnv if multi else TaskEnv)(task))
    for episode in range(2):
        out.put(f"{group}/single/{episode}/reset", env.reset(seed=31 + episode))
        for t in range(WRAPPER_MAX_STEPS):
            if multi:
                out.put(f"{group}/single/{episode}/{t}/agents", np.array(env.agents, dtype=str))
                if not env.agents:
                    break
                result = env.step({a: rng.uniform(-1, 1, shape) for a in env.agents})
                ended = not env.agents
            else:
                result = env.step(rng.uniform(-1, 1, shape))
                ended = result[2] or result[3]
            out.put(f"{group}/single/{episode}/{t}", result)
            if ended:
                break
    out.put(f"{group}/single/reset_with_no_seed", env.reset())

    pool = task.make_pool(4, np.random.default_rng(3))
    if not multi:
        venv = TaskVectorEnv(task, 3, pool=pool)
        out.put(f"{group}/vector/reset", venv.reset(seed=5))
        for t in range(WRAPPER_DECISIONS):
            out.put(f"{group}/vector/{t}", venv.step(rng.uniform(-1, 1, (3,) + shape)))
            out.put(f"{group}/vector/{t}/scenario_id", venv.scenario_id)
        out.put(f"{group}/vector/key", venv._key)
        out.put(f"{group}/vector/reset2", venv.reset())
    for flatten in (True, False):
        sb = (TaskZooSB3VecEnv(task, 2, pool=pool, flatten=flatten) if multi
              else TaskSB3VecEnv(TaskVectorEnv(task, 3, pool=pool), flatten=flatten))
        sb.seed(5)
        part = f"{group}/sb3_{'flat' if flatten else 'dict'}"
        out.put(f"{part}/reset", sb.reset())
        for t in range(WRAPPER_DECISIONS):
            out.put(f"{part}/{t}", sb.step(rng.uniform(-1, 1, (sb.num_envs,) + shape)))
        out.put(f"{part}/scenario_id", (sb if multi else sb.venv).scenario_id)

    # the batch functions, with the complete state and the random keys
    reset = jax.jit(lambda k, p: base.batch_reset(task, k, p))
    step = jax.jit(lambda b, p, a: base.batch_step(task, b, p, a))
    keys, rest = base.reset_keys(jax.random.key(9), 3)
    out.put(f"{group}/batch/keys", {"keys": keys, "next": rest})
    bstate, obs, info = reset(keys, pool)
    out.put(f"{group}/batch/reset", {"bstate": bstate, "obs": obs, "info": info})
    for t in range(WRAPPER_DECISIONS):
        bstate, result = step(bstate, pool, rng.uniform(-1, 1, (3, task.n_slots) + shape))
        out.put(f"{group}/batch/{t}", {"bstate": bstate, "result": result})
    out.put(f"{group}/n_agents", n_agents)
    return out.data


def work(job):
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import jax
    jax.config.update("jax_enable_x64", True)
    import hijax_bluesky
    kind, name = job
    data = (record_task if kind == "task" else record_wrappers)(name)
    return data, (f"source {hijax_bluesky.__file__}; jax {jax.__version__}; numpy {np.__version__}; "
                  f"backend {jax.default_backend()}")


def record(path, workers):
    t0 = time.perf_counter()
    jobs = [("task", n) for n in TASKS] + [("wrappers", n) for n in GYM_TASKS]
    data, infos = {}, set()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for part, info in pool.map(work, jobs):
            if set(part) & set(data):
                raise RuntimeError("two jobs gave the same name")
            data.update(part)
            infos.add(info)
    (info,) = infos
    np.savez_compressed(path, _info=np.array(info), **data)
    print(info)
    print(f"recorded {len(data)} arrays in {time.perf_counter() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", metavar="FILE")
    ap.add_argument("--compare", nargs=2, metavar="FILE")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)
    if not args.record:
        ap.error("give --record or --compare")
    record(args.record, args.workers)
