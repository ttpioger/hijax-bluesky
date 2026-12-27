"""Change check: do the wrappers and ``batch_env`` give the same bits before and after a code change?

``scripts/fingerprint.py`` checks the flight (``env.step``) on recorded episodes. This script
checks the layers above it, with the public classes only, so it runs on an older commit too:
the single wrappers (2 episodes each), the vector and SB3 classes (30 steps, with auto-resets)
and ``batch_env`` for both kinds (30 steps). Seeds and actions are fixed. Float64, CPU or GPU.

    uv run python scripts/wrapper_fingerprint.py --record new.npz
    # the same script on the files of an older commit (no second environment is necessary):
    mkdir /tmp/old && git archive <commit> src | tar -x -C /tmp/old
    PYTHONPATH=/tmp/old/src uv run python scripts/wrapper_fingerprint.py --record old.npz
    uv run python scripts/wrapper_fingerprint.py --compare old.npz new.npz

The comparison is bit for bit, array by array. State arrays have the name of their field, so a
new field shows as "in one file only" and does not move the other names. Exit code 1 if an array
that is in both files differs. With ``--strict``, also if an array is in one file only.
"""
import argparse
import collections
import sys

import numpy as np

T_LIMIT = 200.0     # s, short episodes: the records hold ends of episodes and auto-resets


def record(out):
    import jax
    jax.config.update("jax_enable_x64", True)
    from functools import partial
    import hijax_bluesky
    from hijax_bluesky.extras import batch_env
    from hijax_bluesky.extras.gymnasium_env import CompetitionEnv
    from hijax_bluesky.extras.sb3_env import CompetitionSB3VecEnv, CompetitionZooSB3VecEnv
    from hijax_bluesky.extras.vector_env import CompetitionVectorEnv
    from hijax_bluesky.extras.zoo import CompetitionZooEnv
    from hijax_bluesky.scenario_gen import make_generator
    from hijax_bluesky.types import EnvParams

    data, rng = {}, np.random.default_rng(0)

    def named(tree):
        return {jax.tree_util.keystr(path): leaf
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}

    def put(name, tree):
        if isinstance(tree, dict):
            for k, v in tree.items():
                put(f"{name}/{k}", v)
        elif isinstance(tree, (tuple, list)):
            for i, v in enumerate(tree):
                put(f"{name}/{i}", v)
        elif tree is not None:
            a = np.asarray(tree)
            if a.dtype == object:
                for i, v in enumerate(a):
                    put(f"{name}/{i}", v)
            else:
                data[name] = a

    env = CompetitionEnv(episode_time_limit=T_LIMIT)
    for ep in range(2):
        put(f"gym/{ep}/reset", env.reset(seed=11 + ep))
        for t in range(25):
            result = env.step(rng.uniform(-1, 1, 2))
            put(f"gym/{ep}/{t}", result)
            if result[2] or result[3]:
                break
    zoo = CompetitionZooEnv(n_agents=10, episode_time_limit=T_LIMIT)
    for ep in range(2):
        put(f"zoo/{ep}/reset", zoo.reset(seed=21 + ep))
        for t in range(25):
            if not zoo.agents:
                break
            put(f"zoo/{ep}/{t}", zoo.step({a: rng.uniform(-1, 1, 2) for a in zoo.agents}))
    venv = CompetitionVectorEnv(4, n_scenarios=6, pool_seed=3, episode_time_limit=T_LIMIT)
    put("vector/reset", venv.reset(seed=5))
    for t in range(30):
        put(f"vector/{t}", venv.step(rng.uniform(-1, 1, (4, 2))))
    put("vector/reset2", venv.reset())
    put("vector/scenario_id", venv.scenario_id)
    sb = CompetitionSB3VecEnv(4, n_scenarios=6, pool_seed=3, episode_time_limit=T_LIMIT)
    sb.seed(5)
    put("sb3_sa/reset", sb.reset())
    for t in range(30):
        o, r, d, infos = sb.step(rng.uniform(-1, 1, (4, 2)))
        put(f"sb3_sa/{t}", (o, r, d, [dict(sorted(i.items())) for i in infos]))
    sbm = CompetitionZooSB3VecEnv(2, n_agents=10, n_scenarios=6, pool_seed=3,
                                  episode_time_limit=T_LIMIT)
    sbm.seed(5)
    put("sb3_ma/reset", sbm.reset())
    for t in range(30):
        o, r, d, infos = sbm.step(rng.uniform(-1, 1, (20, 2)))
        put(f"sb3_ma/{t}", (o, r, d, [dict(sorted(i.items())) for i in infos]))
    put("sb3_ma/reset2", sbm.reset())
    params = EnvParams(time_limit=T_LIMIT)
    for kind, sizes in (("ma", dict(n_intruders=0, n_agents=10)), ("sa", dict(n_intruders=10))):
        gen = make_generator("competition", n_obstacles=5, **sizes)
        g = np.random.default_rng(7)
        pool = jax.tree.map(jax.numpy.asarray, batch_env.make_pool([gen.generate(g) for _ in range(6)]))
        step = jax.jit(partial(batch_env.step, kind=kind, params=params))
        b, obs = batch_env.reset(jax.random.split(jax.random.key(9), 3), pool, params)
        put(f"batch_{kind}/reset", (named(b.state), obs))
        n = pool.scenario.ac_mask.shape[1]
        for t in range(30):
            b, tr = step(b, pool, rng.uniform(-1, 1, (3, n, 2)))
            put(f"batch_{kind}/{t}", {
                "state": named(b.state), "scenario_id": b.scenario_id, "obs": tr.obs,
                "reward": tr.reward, "done": named(tr.done), "final_obs": tr.final_obs,
                "final": named(tr.final)})
    info = f"source {hijax_bluesky.__file__}; jax {jax.__version__}; backend {jax.default_backend()}"
    np.savez_compressed(out, _info=np.array(info), **data)
    print(info)
    print(f"recorded {len(data)} arrays, {sum(v.size for v in data.values())} values -> {out}")


def compare(path_a, path_b, strict=False):
    a, b = np.load(path_a), np.load(path_b)
    print("A:", a["_info"])
    print("B:", b["_info"])
    names_a, names_b = set(a.files) - {"_info"}, set(b.files) - {"_info"}
    group = lambda k: k.split("/")[0] + (" reset" if "/reset" in k else " step")
    only = collections.Counter((group(k), k.split("/")[-1]) for k in names_a ^ names_b)
    total, bad, worst = collections.Counter(), collections.defaultdict(list), 0.0
    for k in sorted(names_a & names_b):
        x, y = a[k], b[k]
        total[group(k)] += 1
        if x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes():
            continue
        diff = (float(np.abs(x.astype(float) - y.astype(float)).max())
                if x.shape == y.shape and x.dtype.kind in "fiub" else float("nan"))
        worst = max(worst, diff) if diff == diff else float("nan")
        bad[group(k)].append((k, diff))
    for g in sorted(total):
        print(f"{g:16s} arrays in both files: {total[g]:6d}   not the same bits: {len(bad[g])}")
        for k, diff in bad[g][:8]:
            print(f"    {k}   largest absolute difference {diff:.3e}")
    for (g, leaf), n in sorted(only.items()):
        print(f"in one file only: {g}, {leaf}: {n} arrays")
    n_bad = sum(len(v) for v in bad.values())
    print(f"total: {sum(total.values())} arrays in both files, {n_bad} not the same bits, "
          f"largest absolute difference {worst:.3e}")
    if strict:
        same = n_bad == 0 and names_a == names_b and len(names_a) > 0
        print("strict: " + ("all arrays are equal" if same else "FAILED"))
        return same
    return n_bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", metavar="FILE")
    ap.add_argument("--compare", nargs=2, metavar="FILE")
    ap.add_argument("--strict", action="store_true",
                    help="with --compare: an array that is in one file only is a failure too")
    args = ap.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare, args.strict) else 1)
    if not args.record:
        ap.error("give --record or --compare")
    record(args.record)
