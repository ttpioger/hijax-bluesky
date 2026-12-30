"""Record one-step cases of the vertical flight from BlueSky (plan step P5a).

Run this script with the Python of the reference repo (it has BlueSky):

    cd ~/PycharmProjects/hijax-bluesky
    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_vertical.py

The script does not import JAX or this package. It writes ``tests/golden/primitives3.npz``.

One case = the state of one A320 before an update, written into the arrays of ``bs.traf``
(also the acceleration ``ax``), then one ``bs.sim.step()``. The cases are independent.

- ``dt1_in_<name>``, ``dt1_out_<name>``: ``[case]``, simulator step 1 s.
- ``dt5_in_<name>``, ``dt5_out_<name>``: the same with ``DT 5``.
- ``dt1_group``, ``dt5_group``: the name of the case group.
- ``act_*``: ``VerticalSpeedAction.execute`` of the reference repo (scale 12.5 m/s).

Outputs with another meaning than their BlueSky name: ``tgt_alt``, ``tgt_vs`` and ``tgt_tas`` are
the targets after ``PerfOAP.limits`` (``tgt_vs`` can be negative), ``ap_vs`` and ``ap_tas`` are the
values of the autopilot, ``altsel`` is ``swaltsel`` (False: the altitude is captured), ``p``,
``rho`` and ``temp`` are the atmosphere at the altitude before the step.

"Below, equal, above" a limit means the neighbour numbers in float64. Each group name says which
rule of the plan it is for. All arrays are float64, ``altsel`` too (0 or 1).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_golden import DEFAULT_REF, REPO, save, versions  # noqa: E402

FT, FPM = 0.3048, 0.00508
HMAX, VSMAX, VMINTO = 11060.0, 16.04, 74.5        # A320; the script checks them against BlueSky
DVS = 300 * FPM                                   # m/s, change of the vertical speed in 1 s
VS_SCALE = 12.5                                   # m/s, ACTION_2_MS of descent and vertical_cr
CHUNK = 400                                       # aircraft at the same time (conflict detection is N x N)
INPUTS = ("lat", "lon", "hdg", "ap_trk", "tas", "selspd", "ax", "alt", "vs", "selalt", "selvs")

OUTPUTS = {
    "lat": lambda t: t.lat, "lon": lambda t: t.lon, "hdg": lambda t: t.hdg, "tas": lambda t: t.tas,
    "cas": lambda t: t.cas, "ax": lambda t: t.ax, "distflown": lambda t: t.distflown,
    "alt": lambda t: t.alt, "vs": lambda t: t.vs, "selalt": lambda t: t.selalt,
    "p": lambda t: t.p, "rho": lambda t: t.rho, "temp": lambda t: t.Temp,
    "phase": lambda t: t.perf.phase, "vmin": lambda t: t.perf.vmin, "vmax": lambda t: t.perf.vmax,
    "drag": lambda t: t.perf.drag, "max_thrust": lambda t: t.perf.max_thrust,
    "thrust": lambda t: t.perf.thrust, "fuelflow": lambda t: t.perf.fuelflow,
    "axmax": lambda t: t.perf.axmax, "ap_tas": lambda t: t.ap.tas, "ap_vs": lambda t: t.ap.vs,
    "tgt_tas": lambda t: t.aporasas.tas, "tgt_vs": lambda t: t.aporasas.vs,
    "tgt_alt": lambda t: t.aporasas.alt, "altsel": lambda t: t.swaltsel,
}


def near(x, *steps):
    """Give the number before x, x, the number after x, and x + step for each step."""
    return [np.nextafter(x, -np.inf), float(x), np.nextafter(x, np.inf)] + [x + s for s in steps]


class Cases:
    """Collects the case inputs. A value that a group does not set has a default."""

    def __init__(self, rng):
        self.rng, self.rows, self.groups = rng, [], []

    def add(self, group, **values):
        row = dict(lat=52.0, lon=4.0, hdg=90.0, ap_trk=90.0, tas=180.0, selspd=150.0, ax=0.0,
                   alt=3000.0, vs=0.0, selvs=0.0)
        row.update(values)
        row.setdefault("selalt", row["alt"])
        self.rows.append([float(row[k]) for k in INPUTS])
        self.groups.append(group)

    def arrays(self):
        table = np.array(self.rows)
        return {k: table[:, i].copy() for i, k in enumerate(INPUTS)}, np.array(self.groups)


def random_cases(c, n):
    r = c.rng
    for i in range(n):
        alt = r.choice([r.uniform(0, 30), r.uniform(20, 400), r.uniform(200, 5000), r.uniform(0, HMAX),
                        r.uniform(10000, HMAX)])
        far = r.uniform(-1, 1) * r.choice([1.0, 20.0, 100.0, 5000.0])
        alt = float(np.round(alt, 6)) if i % 2 else float(alt)
        c.add("random", lat=r.uniform(48, 56), lon=r.uniform(-2, 10), hdg=r.uniform(0, 360),
              ap_trk=r.uniform(-180, 360), tas=r.uniform(20, 245), selspd=r.uniform(40, 200),
              ax=r.choice([0.0, r.uniform(-3, 3)]), alt=alt,
              vs=r.choice([0.0, r.uniform(-16, 16)]), selalt=max(0.0, alt + far),
              selvs=r.choice([0.0, r.uniform(-25, 25)], p=[0.2, 0.8]))


def phase_cases(c):
    """Rules 1 to 4: each altitude limit times each climb-rate limit, at four airspeeds."""
    alts = [a for k in (75, 1000, 10000, 35000) for a in near(k * FT, -1e-6, 1e-6)]
    alts += near(11000.0, -1e-6, 1e-6) + [0.0, 350.0, 2000.0, 5000.0, 11030.0, HMAX]
    rates = near(150 * FPM) + near(-150 * FPM) + [0.0, -0.0, 12.5, -12.5]
    for i, (alt, vs, tas) in enumerate(product(alts, rates, (55.0, 95.0, 170.0, 238.0))):
        c.add("phase", alt=alt, vs=vs, tas=tas, selspd=(60.0, 85.0, 120.0, 175.0)[i % 4],
              ax=(0.0, 0.4, -0.6)[i % 3], selalt=(alt, 0.0, alt + 900.0, 6000.0)[i // 4 % 4], selvs=vs)


def slow_cases(c):
    """Rule 4: the thrust in flight has a lowest speed of 10 m/s, the take-off thrust has not."""
    for alt, tas, vs in product((0.0, 10.0, 75 * FT, 300.0, 4000.0, 10900.0),
                                near(10.0) + [0.5, 3.0, 9.0, 11.0], (0.0, 5.0, -5.0)):
        c.add("slow", alt=alt, tas=tas, vs=vs, selspd=30.0, selalt=alt + 500, selvs=vs)


def autopilot_cases(c):
    """Rule 5: the 0.1 m/s limit of the selected vertical speed, and the ceiling."""
    for selvs, far, vs in product(near(0.1) + near(-0.1) + [0.0, -0.0, 0.05, -0.05, 6.0, -6.0],
                                  (400.0, -400.0, 0.0, 7.0, -7.0), (0.0, 3.0, -3.0)):
        c.add("ap_vs", alt=2500.0, vs=vs, selalt=2500.0 + far, selvs=selvs)
    for selalt, alt, tas in product(near(HMAX, 1.0, 40000.0),
                                    near(HMAX, -5.0, -12.0, -200.0, 0.4), (200.0, 238.0)):
        c.add("hmax", alt=alt, tas=tas, vs=8.0, selalt=selalt, selvs=12.5, selspd=140.0)
    for vs in (2.3e-8, -2.3e-8, 1e-16, -1e-16):          # rule 13, the intruders of creconfs
        for alt in (2000.0, 3048.0, 3512.25):
            c.add("intruder", alt=alt, vs=vs, selvs=vs)


def limit_cases(c):
    """Rule 7 and 8: above vsmax with each sign of 1 - ax / axmax, and on the ground below vminto."""
    for selvs, ax, vs, far, alt in product(
            near(VSMAX) + near(-VSMAX) + [25.0, -25.0], (0.0, 0.3, -0.3, 1.4, 2.6, 4.0, -4.0),
            (0.0, 14.0, -14.0), (900.0, -900.0), (2500.0,)):
        c.add("vsmax", alt=alt, ax=ax, vs=vs, selalt=alt + far, selvs=selvs)
    for tas, alt, vs, selalt in product(near(VMINTO) + [40.0, 80.0], (0.0, 10.0, 75 * FT, 23.0),
                                        (0.0, 1.0, -1.0, 5.0, -5.0), (0.0, 10.0, 40.0, 4000.0)):
        c.add("vminto", alt=alt, tas=tas, vs=vs, selalt=selalt, selvs=8.0, selspd=70.0)


def capture_cases(c, dt):
    """Rule 9: the capture distance is 1.05 dt max(limited speed, speed before)."""
    # with these speeds 1.05 * (dt * v) has few bits, so alt + distance is exact
    for v, small, side, alt in product((2.5, 5.0, 10.0, 12.5), (0.0, 1.5), (1.0, -1.0), (2048.0, 1024.0)):
        d = 1.05 * abs(dt * v)
        for selalt in near(alt + side * d):
            c.add("capture_vs", alt=alt, vs=side * v, selalt=selalt, selvs=side * max(small, 0.2))
            c.add("capture_vs", alt=alt, vs=-side * v, selalt=selalt, selvs=side * max(small, 0.2))
            c.add("capture_tgt", alt=alt, vs=side * small, selalt=selalt, selvs=side * v)
    # to the ground: the distance is the altitude
    for v, vs in product((2.5, 5.0, 10.0, 12.5), (0.0, -1.0, -1.5, -2.5)):
        for alt in near(1.05 * abs(dt * v)):
            c.add("capture_ground", alt=alt, vs=vs, tas=120.0, selalt=0.0, selvs=-v)
    # between the two products: one of the two speeds captures, the other does not
    for lo, hi, side in product((0.5, 3.0), (7.0, 12.0), (1.0, -1.0)):
        for f in (0.3, 0.7):
            d = side * 1.05 * dt * (lo + f * (hi - lo))
            c.add("capture_between", vs=side * hi, selalt=3000.0 + d, selvs=side * lo)
            c.add("capture_between", vs=side * lo, selalt=3000.0 + d, selvs=side * hi)
    # the limited speed is not the speed of the autopilot: above vsmax, and on the ground
    for selvs, ax, vs, side in product((18.0, 25.0), (0.5, 0.9, -0.5, 2.6), (0.0, 2.0), (1.0, -1.0)):
        for d in (2.0, 5.0, 9.0, 14.0, 17.5, 20.0, 23.0, 30.0):
            c.add("capture_vsmax", alt=2500.0, ax=ax, vs=side * vs, selalt=2500.0 + side * d * dt,
                  selvs=side * selvs)
    for alt, d, vs in product((5.0, 12.0), (0.5, 3.0, 5.0, 9.0), (0.0, 1.0, -1.0, 4.0, -4.0)):
        for side in (1.0, -1.0):
            c.add("capture_vminto", alt=alt, tas=50.0, vs=vs, selalt=max(0.0, alt + side * d), selvs=8.0)
    # the vertical speed after a capture, rule 9 and 10: 1.524 m/s is still one step to zero
    for vs, side in product(near(DVS) + near(-DVS) + [0.0, -0.0, 0.4, -0.4, 1.6, -1.6, 6.0, -6.0],
                            (0.0, 1.0, -1.0)):
        for d in (0.0, 1e-6, 0.3):
            c.add("capture_level", vs=vs, selalt=3000.0 + side * d, selvs=0.0)


def acceleration_cases(c):
    """Rule 10: |delta_vs| > 300 ft/min, for a climb and a descent that are not captured."""
    for goal, change, side in product((4.0, 10.0), (DVS, -DVS), (1.0, -1.0)):
        for vs in near(side * (goal + change), 0.01, -0.01):
            c.add("vs_change", vs=vs, selalt=3000.0 + side * 1500.0, selvs=side * goal)


def make_cases(dt, seed):
    c = Cases(np.random.default_rng(seed))
    random_cases(c, 1500 if dt == 1.0 else 600)
    if dt == 1.0:
        phase_cases(c)
        slow_cases(c)
    autopilot_cases(c)
    limit_cases(c)
    capture_cases(c, dt)
    acceleration_cases(c)
    return c.arrays()


def fly(bs, cases, dt):
    """Give the outputs of one update for all cases."""
    n = len(cases["alt"])
    out = {k: np.empty(n) for k in OUTPUTS}
    t = bs.traf
    for start in range(0, n, CHUNK):
        rows = np.resize(np.arange(start, min(start + CHUNK, n)), CHUNK)   # the last chunk repeats rows
        for name in INPUTS:
            target = t.ap.trk if name == "ap_trk" else getattr(t, name)
            assert target.shape == (CHUNK,), name
            target[:] = cases[name][rows]
        t.trk[:], t.gs[:], t.distflown[:] = t.hdg, t.tas, 0.0
        t.cas[:] = bs.tools.aero.vtas2cas(t.tas, t.alt)
        t.swlnav[:] = t.swvnav[:] = t.swvnavspd[:] = False
        bs.sim.step()
        assert float(bs.sim.simdt) == dt, f"simdt is {bs.sim.simdt}, not {dt}"
        assert t.ntraf == CHUNK and not np.any(t.cr.active) and t.wind.winddim == 0
        k = min(CHUNK, n - start)
        for name, get in OUTPUTS.items():
            out[name][start:start + k] = np.asarray(get(t), dtype=float)[:k]
    bad = [k for k, v in out.items() if not np.isfinite(v).all()]
    assert not bad, f"not finite: {bad}"
    return out


def start(bs, dt):
    """Make the aircraft and set the simulator step."""
    bs.traf.reset()
    for i in range(CHUNK):
        bs.traf.cre(f"V{i:03d}", actype="A320", aclat=52.0, aclon=4.0, achdg=90.0, acspd=150.0, acalt=3000.0)
    bs.stack.stack("RESO OFF")
    bs.stack.stack(f"DT {dt:g};FF")
    bs.sim.step()                               # the commands take effect
    bs.sim.step()


def action_cases(bs, action_class, seed):
    """Rule 12. 0.008 * 12.5 m/s is level flight, the next number is not."""
    rng = np.random.default_rng(seed)
    values = near(0.008) + near(-0.008) + [0.0, -0.0, 0.004, -0.004, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5]
    rows = list(product((0.0, 10.0, 720.0, 3048.0, 3999.123456, 11060.0), values))
    rows += [(720.0, a) for a in near(-0.016)]                       # the target altitude is about 0 m
    rows += list(zip(rng.uniform(0, HMAX, 300), rng.uniform(-1.5, 1.5, 300)))
    alt, action = np.array(rows).T
    act, out = action_class(vs_scale=VS_SCALE), np.empty((2, len(alt)))
    for i in range(len(alt)):
        bs.traf.alt[0] = alt[i]
        act.execute("V000", np.array([action[i]])[0])
        out[:, i] = bs.traf.selalt[0], bs.traf.selvs[0]
    return dict(act_alt=alt, act_action=action, act_selalt=out[0], act_selvs=out[1],
                act_scale=np.array(VS_SCALE))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF, help="reference repo (bluesky-gym)")
    ap.add_argument("--out", type=Path, default=REPO / "tests" / "golden" / "primitives3.npz")
    args = ap.parse_args()
    sys.path.insert(0, str(args.ref))
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import bluesky as bs
    from core.actions import VerticalSpeedAction
    if bs.sim is None:
        bs.init(mode="sim", detached=True)

    t0, arrays = time.perf_counter(), {}
    for dt, tag, seed in ((1.0, "dt1", 51), (5.0, "dt5", 52)):
        start(bs, dt)
        perf = bs.traf.perf
        assert (perf.hmax[0], perf.vsmax[0], perf.vminto[0]) == (HMAX, VSMAX, VMINTO)
        cases, group = make_cases(dt, seed)
        out = fly(bs, cases, dt)
        again = fly(bs, {k: v[::-1].copy() for k, v in cases.items()}, dt)
        assert all(out[k].tobytes() == again[k][::-1].tobytes() for k in out), "the cases are not independent"
        arrays.update({f"{tag}_in_{k}": v for k, v in cases.items()})
        arrays.update({f"{tag}_out_{k}": v for k, v in out.items()})
        arrays[f"{tag}_group"] = group
        print(tag, len(group), "cases;", dict(zip(*np.unique(group, return_counts=True))))
        print("   phases", dict(zip(*np.unique(out["phase"], return_counts=True))),
              "negative limited speed", int((out["tgt_vs"] < 0).sum()),
              "captured", int((out["altsel"] == 0).sum()),
              "vs is -0.0", int(((out["vs"] == 0) & np.signbit(out["vs"])).sum()))
    arrays.update(action_cases(bs, VerticalSpeedAction, 53))
    arrays["vsdef"] = np.asarray(bs.traf.ap.vsdef[:1], dtype=float)
    meta = {"kind": "primitives3", "versions": versions(args.ref), "vs_scale": VS_SCALE}
    mb = save(args.out, meta, arrays)
    print(f"{args.out.name} {mb:.2f} MB, {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
