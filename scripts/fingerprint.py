"""Machine check: does the JAX simulator give the same result on two machines?

The script flies the recorded episodes of ``tests/golden/`` (recorded scenarios and
recorded actions, no policy, no random number) with ``jit`` in float64. It writes a
fingerprint file. Run it on each machine, then compare the files.

    uv run python scripts/fingerprint.py --name laptop_cpu
    JAX_PLATFORMS=cpu uv run python scripts/fingerprint.py --name daic_cpu
    uv run python scripts/fingerprint.py --name daic_gpu
    uv run python scripts/fingerprint.py --compare results/fingerprint_laptop_cpu.json results/fingerprint_daic_gpu.json

Per episode the file holds:

- ``counters``: the eight score counters of each aircraft at the end, and a checksum of
  the end flags of all decisions;
- ``state``: position, heading, speed and distance flown of each aircraft at the end;
- ``sha256``: a checksum of the exact bits of the state after each decision.

Result of a comparison, per episode: counters equal or not; bits equal or not; the
largest difference of each state value at the end. The exit code is 1 if a counter or an
end flag differs. With ``--strict`` (a check of a code change on one machine) it is also 1 if
the state bits, any other value or the list of the episodes differ.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATE = ["lat", "lon", "hdg", "tas", "distflown"]
COUNTERS = ["flight_time", "waypoint_reached", "intrusion_events", "intrusion_time",
            "sector_exit_events", "time_outside_sector", "restricted_area_events",
            "time_in_restricted_area"]


def fly(path):
    import jax

    sys.path.insert(0, str(ROOT / "tests"))
    from hijax_bluesky import env
    from replay import setup

    d = np.load(path)
    d = {k: d[k] for k in d.files}
    sc, params, _ = setup(d)
    step = jax.jit(partial(env.step, params=params))
    state = env.reset(sc, params)
    n_slots = sc.ac_mask.shape[0]
    bits, flags = hashlib.sha256(), hashlib.sha256()
    for t in range(d["actions"].shape[0]):
        action = np.zeros((n_slots, 2))               # a new array at each call
        if d["actions"].ndim == 2:                    # single agent: one action per decision
            action[0] = d["actions"][t]
        else:
            action[:d["actions"].shape[1]] = np.nan_to_num(d["actions"][t])
        state, _, done = step(state, sc, action)
        for name in STATE:
            bits.update(np.asarray(getattr(state.ac, name), np.float64).tobytes())
        for x in done:
            flags.update(np.asarray(x).astype(np.uint8).tobytes())
    return {
        "decisions": int(d["actions"].shape[0]),
        "counters": {k: np.asarray(getattr(state.metrics, k), np.float64).tolist() for k in COUNTERS},
        "flags_sha256": flags.hexdigest(),
        "state": {k: np.asarray(getattr(state.ac, k), np.float64).tolist() for k in STATE},
        "sha256": bits.hexdigest(),
    }


def _exact_json(value):
    """A typed, byte-exact representation of a JSON value.

    Python's ``==`` considers ``0.0 == -0.0`` and ``1 == 1.0``. Strict
    fingerprints must not: retain numeric types and the float64 bytes.
    """
    if isinstance(value, dict):
        return ("dict", tuple((k, _exact_json(value[k])) for k in sorted(value)))
    if isinstance(value, list):
        return ("list", tuple(_exact_json(v) for v in value))
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", np.float64(value).tobytes().hex())
    if value is None:
        return ("none",)
    return (type(value).__name__, value)


def compare(path_a, path_b, strict=False):
    a, b = json.loads(Path(path_a).read_text()), json.loads(Path(path_b).read_text())
    print(f"A: {a['info']['name']}  {a['info']['backend']}  {a['info']['devices']}  jax {a['info']['jax']}")
    print(f"B: {b['info']['name']}  {b['info']['backend']}  {b['info']['devices']}  jax {b['info']['jax']}")
    names = sorted(set(a["episodes"]) & set(b["episodes"]))
    if len(names) != len(a["episodes"]) or len(names) != len(b["episodes"]):
        print(f"NOTE: only {len(names)} episodes are in both files")
    n_counters = n_bits = 0
    worst = dict.fromkeys(STATE, 0.0)
    for name in names:
        x, y = a["episodes"][name], b["episodes"][name]
        same_counters = x["counters"] == y["counters"] and x["flags_sha256"] == y["flags_sha256"]
        same_bits = x["sha256"] == y["sha256"]
        n_counters += same_counters
        n_bits += same_bits
        for k in STATE:
            worst[k] = max(worst[k], float(np.abs(np.array(x["state"][k]) - np.array(y["state"][k])).max()))
        if not same_counters:
            print(f"  counters or end flags differ: {name}")
    print(f"episodes: {len(names)}")
    print(f"counters and end flags equal: {n_counters} of {len(names)}")
    print(f"state bits equal at each decision: {n_bits} of {len(names)}")
    print("largest difference of the end state: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    if strict:
        same = (bool(a["episodes"]) and bool(b["episodes"])
                and _exact_json(a["episodes"]) == _exact_json(b["episodes"]))
        print("strict: " + ("each value of each episode is equal" if same else
                            "FAILED, a value or the list of the episodes is not equal"))
        return same
    return n_counters == len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="Name of the machine, for the output file.")
    ap.add_argument("--compare", nargs=2, metavar="FILE", help="Compare two fingerprint files.")
    ap.add_argument("--strict", action="store_true",
                    help="With --compare: another bit or an episode in one file only is a failure.")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    if args.compare:
        raise SystemExit(0 if compare(*args.compare, args.strict) else 1)
    if not args.name:
        ap.error("give --name or --compare")

    import jax
    jax.config.update("jax_enable_x64", True)
    files = sorted(p for p in (ROOT / "tests" / "golden").glob("*.npz")
                   if p.name.startswith(("ma_", "sa_")))
    t0 = time.perf_counter()
    episodes = {p.name: fly(p) for p in files}
    info = {"name": args.name, "date": time.strftime("%Y-%m-%d %H:%M"), "jax": jax.__version__,
            "numpy": np.__version__, "backend": jax.default_backend(),
            "devices": [str(x) for x in jax.devices()],
            "device_kind": getattr(jax.devices()[0], "device_kind", ""),
            "platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "seconds": time.perf_counter() - t0}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"fingerprint_{args.name}.json"
    path.write_text(json.dumps({"info": info, "episodes": episodes}, indent=1))
    print(f"{len(episodes)} episodes, {info['seconds']:.0f} s, backend {info['backend']}, wrote {path}")


if __name__ == "__main__":
    main()
