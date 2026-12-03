"""Speed benchmark of the JAX simulator at several batch sizes.

One measurement = ``decisions`` calls of ``batch.step`` (auto-reset on) on
``batch`` episodes, with uniform random actions. No observation, no reward.
With ``--env obs``: calls of ``extras.batch_env.step`` (the flight, the
observation and the default reward).

- Loop "scan": all decisions run in one compiled function (``lax.scan``). The
  random actions are made in that function. This is the speed with a policy in JAX.
- Loop "host": one call of the compiled step per decision from Python, with a
  NumPy action array. This is the speed with a policy outside JAX.

Reported: environment decisions per second (``batch * decisions / time``) and
aircraft seconds per second (decisions * 10 s * aircraft slots). The compile
time is measured apart (first call). The time is the best of ``--repeats`` runs.

Run (CPU or GPU; the device is the default device of JAX):

    uv run python scripts/benchmark.py --name laptop_cpu

Output: a table on the screen and ``results/benchmark_<name>.json``.
"""

import argparse
import json
import os
import platform
import time
from functools import partial
from pathlib import Path

import numpy as np

KINDS = {  # name -> (agents, intruders)
    "ma10": (10, 0),
    "ma20": (20, 0),
    "sa": (1, 10),
}


def make_pool(kind, n_scenarios, seed, dtype, with_obs=False):
    from hijax_bluesky import scenario_np
    from hijax_bluesky.scenario_gen import make_generator

    n_agents, n_intruders = KINDS[kind]
    gen = make_generator("competition", n_obstacles=5, n_intruders=n_intruders, n_agents=n_agents)
    rng = np.random.default_rng(seed)
    scs = []
    for _ in range(n_scenarios):
        s = gen.generate(rng)
        if with_obs:
            scs.append(s)
            continue
        scs.append(scenario_np.to_arrays(
            s, n_aircraft=n_agents + n_intruders, n_areas=5, n_area_vertices=16, dtype=dtype))
    if with_obs:
        from hijax_bluesky.extras import batch_env
        return batch_env.make_pool(scs, n_aircraft=n_agents + n_intruders, dtype=dtype)
    return scenario_np.stack(scs)


def measure(kind, batch_size, dtype, loop, decisions, repeats, n_scenarios, seed, env="core"):
    import jax
    import jax.numpy as jnp
    from jax import lax

    from hijax_bluesky import batch
    from hijax_bluesky.types import EnvParams

    params = EnvParams()
    pool = jax.tree.map(jnp.asarray, make_pool(kind, n_scenarios, seed, dtype, env == "obs"))
    if env == "obs":
        from hijax_bluesky.extras import batch_env
        n = pool.scenario.ac_mask.shape[1]
        reset = jax.jit(lambda keys, pool: batch_env.reset(keys, pool, params)[0])

        def step_fn(b, pool, action, params):
            # the sum makes the compiler keep the observation and the reward
            b, tr = batch_env.step(b, pool, action, "sa" if kind == "sa" else "ma", params)
            used = sum(jnp.sum(x) for x in tr.obs.values()) + jnp.sum(tr.reward)
            return b, used, None, tr.done
    else:
        n = pool.ac_mask.shape[1]
        reset = jax.jit(partial(batch.reset, params=params))
        step_fn = batch.step
    b0 = reset(jax.random.split(jax.random.key(seed), batch_size), pool)
    jax.block_until_ready(b0)

    if loop == "scan":
        def rollout(b, key):
            def body(carry, k):
                b, ended = carry
                action = jax.random.uniform(k, (batch_size, n, 2), dtype, -1.0, 1.0)
                b, used, _, done = step_fn(b, pool, action, params)
                return (b, ended + jnp.sum(done.episode, dtype=jnp.int32)), used
            (b, ended), used = lax.scan(body, (b, jnp.zeros((), jnp.int32)),
                                        jax.random.split(key, decisions))
            return b, ended, used
        run = jax.jit(rollout)
    else:
        step = jax.jit(partial(step_fn, params=params))
        rng = np.random.default_rng(seed)

        def run(b, key):
            ended = 0
            for _ in range(decisions):
                action = rng.uniform(-1.0, 1.0, (batch_size, n, 2)).astype(dtype)   # a new array
                b, used, _, done = step(b, pool, action)
                ended += int(np.asarray(done.episode).sum())
            return b, ended, used

    t0 = time.perf_counter()
    out = run(b0, jax.random.key(1))
    jax.block_until_ready(out)
    first = time.perf_counter() - t0
    times = []
    for r in range(repeats):
        t0 = time.perf_counter()
        out = run(b0, jax.random.key(2 + r))
        jax.block_until_ready(out)
        times.append(time.perf_counter() - t0)
    best = min(times)
    state = out[0].state
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(state.ac)), "not finite"
    assert state.ac.lat.dtype == np.dtype(dtype), state.ac.lat.dtype
    total = batch_size * decisions
    return {
        "kind": kind, "env": env, "aircraft": n, "batch": batch_size, "dtype": np.dtype(dtype).name, "loop": loop,
        "decisions": decisions, "seconds_best": best, "seconds_all": times,
        "first_call_seconds": first, "compile_seconds": max(first - best, 0.0),
        "decisions_per_second": total / best,
        "aircraft_seconds_per_second": total * params.action_frequency * n / best,
        "episodes_ended": int(out[1]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Name of the machine, for the output file.")
    ap.add_argument("--kinds", nargs="+", default=["ma10", "ma20", "sa"], choices=list(KINDS))
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 16, 64, 256, 1024, 4096])
    ap.add_argument("--dtypes", nargs="+", default=["float64", "float32"],
                    choices=["float64", "float32"])
    ap.add_argument("--loops", nargs="+", default=["scan", "host"], choices=["scan", "host"])
    ap.add_argument("--env", default="core", choices=["core", "obs"],
                    help="core: batch.step. obs: extras.batch_env.step (observation and reward).")
    ap.add_argument("--decisions", type=int, default=100, help="Decisions per measurement.")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--scenarios", type=int, default=32, help="Scenarios in the pool.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x64", type=int, default=1, choices=[0, 1],
                    help="0: jax_enable_x64 off. Then only float32 is possible.")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if not args.x64 and "float64" in args.dtypes:
        ap.error("--x64 0 needs --dtypes float32")

    import jax
    jax.config.update("jax_enable_x64", bool(args.x64))
    info = {
        "name": args.name, "date": time.strftime("%Y-%m-%d %H:%M"), "jax": jax.__version__,
        "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
        "device_kind": getattr(jax.devices()[0], "device_kind", ""),
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "x64": bool(args.x64), "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    print(json.dumps(info, indent=1))
    rows = []
    head = (f"{'kind':5s} {'dtype':8s} {'loop':5s} {'batch':>6s} {'decisions/s':>12s} "
            f"{'aircraft s/s':>13s} {'best s':>8s} {'compile s':>9s}")
    print(head)
    for kind in args.kinds:
        for dtype in args.dtypes:
            for loop in args.loops:
                for batch_size in args.batch:
                    row = measure(kind, batch_size, np.dtype(dtype).type, loop, args.decisions,
                                  args.repeats, args.scenarios, args.seed, args.env)
                    rows.append(row)
                    print(f"{kind:5s} {dtype:8s} {loop:5s} {batch_size:6d} "
                          f"{row['decisions_per_second']:12.0f} "
                          f"{row['aircraft_seconds_per_second']:13.3g} {row['seconds_best']:8.3f} "
                          f"{row['compile_seconds']:9.1f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"benchmark_{args.name}.json"
    path.write_text(json.dumps({"info": info, "rows": rows}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
