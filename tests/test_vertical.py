"""One update with vertical motion against BlueSky (``golden/primitives3.npz``, plan step P5a).

The file holds 7,202 independent one-step cases: the state of one A320 before an update, written
into the arrays of BlueSky, and the values after one ``bs.sim.step()``, with 1 s and with 5 s
(``scripts/record_vertical.py``). The groups have cases below, at and above each limit of the rules.

- Plain JAX must give the same bytes (so -0.0 is not 0.0). One exception, see ``PLAIN_HIGH``.
- With ``jit``, ``vmap`` and ``lax.scan`` the values of ``EXACT`` must have the same bytes: the
  flight phase, the speed limits, the capture flag, the targets that no round-off reaches and the
  new altitude. The other values can differ by round-off, see ``LIMIT``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from backend import GPU, at_least
from hijax_bluesky import aero, constants, kinematics, perf
from hijax_bluesky.constants import FPM, FT

INPUTS = ("lat", "lon", "hdg", "ap_trk", "tas", "selspd", "ax", "alt", "vs", "selalt", "selvs")
OUTPUTS = ("lat", "lon", "hdg", "tas", "cas", "ax", "distflown", "alt", "vs", "selalt", "p", "rho", "temp",
           "phase", "vmin", "vmax", "drag", "max_thrust", "thrust", "fuelflow", "axmax", "ap_tas",
           "ap_vs", "tgt_tas", "tgt_vs", "tgt_alt", "altsel")
DISCRETE = ("phase", "vmin", "vmax", "altsel")                 # exact on a GPU too
EXACT = DISCRETE + ("ap_vs", "tgt_alt", "selalt", "alt")
MODES = ("plain", "jit", "vmap", "scan")

# The error of these values is relative, |difference| / max(|value|, floor): their size goes from
# 1e3 to 1e9 in the cases (the drag at 0.5 m/s is very large), and the thrust goes through 0.
FLOOR = {"p": 0.0, "rho": 0.0, "drag": 0.0, "max_thrust": 0.0, "thrust": 1e4, "fuelflow": 0.1}

# Limits approved by the user on 2026-12-30 (D43). Rule R2: 10 times the largest value
# measured with ``jit``, ``vmap`` and ``scan``, rounded up to one digit (jax 0.12.1, laptop CPU).
# Measured on the record and on 70,000 more random cases of the same recorder, because the record
# alone has few turns and few speed changes (``results/p5a_vertical_measure.txt``).
# Units: deg, m, m/s, m/s2, K; relative for the names in ``FLOOR``.
LIMIT = {
    "lat": 8e-14, "lon": 2e-14, "hdg": 3e-12, "tas": 2e-11, "cas": 6e-11, "ax": 3e-13,
    "distflown": 6e-11, "vs": 3e-13, "p": 2e-14, "rho": 2e-14, "temp": 6e-13, "drag": 2e-14,
    "max_thrust": 4e-13, "thrust": 2e-13, "fuelflow": 2e-13, "axmax": 3e-13, "ap_tas": 4e-11,
    "tgt_tas": 4e-11, "tgt_vs": 2e-11, "command": 2e-10}

# Exception of plain JAX, approved by the user on 2026-12-30 (D42), only above 35,000 ft: ``jnp.log`` differs from ``np.log`` by 1 ulp
# for some arguments (thrust segment 3). Measured: 1 case of the record, 2.6e-16 relative. In the
# 70,000 other cases ``jnp.exp`` above 11,000 m also moves the last bit of the atmosphere.
PLAIN_HIGH = {"max_thrust": 3e-15}


@pytest.fixture(scope="module")
def cases(golden):
    d = golden("primitives3.npz")
    return {k: d[k] for k in d.files}


def fly(d, tag, mode):
    """Give the outputs of one update of all cases, with the names of the record."""
    dt = {"dt1": 1.0, "dt5": 5.0}[tag]
    x = {k: jnp.asarray(d[f"{tag}_in_{k}"]) for k in INPUTS}
    ac = kinematics.Aircraft(**x, cas=jnp.zeros_like(x["lat"]), distflown=jnp.zeros_like(x["lat"]))

    def one(a):
        return kinematics.substep_vertical(a, dt), aero.vatmos(a.alt)

    (new, aux), (p, rho, temp) = {
        "plain": one, "jit": jax.jit(one), "vmap": jax.jit(jax.vmap(one)),
        "scan": jax.jit(lambda a: lax.scan(lambda carry, row: (carry, one(row)), 0, a)[1])}[mode](ac)
    values = {**new._asdict(), **aux.perf._asdict(), **aux._asdict(), "vmin": aux.vmin_cas,
              "vmax": aux.vmax_cas, "p": p, "rho": rho, "temp": temp}
    return {k: np.asarray(values[k]) for k in OUTPUTS}


def error(name, got, want):
    diff = np.abs(got - want)
    return diff / np.maximum(np.abs(want), FLOOR[name]) if name in FLOOR else diff


def other_bytes(got, want):
    return np.asarray(got, np.float64).view(np.int64) != np.asarray(want, np.float64).view(np.int64)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tag", ["dt1", "dt5"])
def test_one_update_against_bluesky(cases, tag, mode):
    got, group = fly(cases, tag, mode), cases[f"{tag}_group"]
    high = cases[f"{tag}_in_alt"] > 35000 * FT
    wrong = {}
    for name in OUTPUTS:
        want = cases[f"{tag}_out_{name}"]
        assert got[name].shape == want.shape and np.isfinite(got[name]).all(), name
        assert got[name].dtype == {"phase": np.int32, "altsel": np.bool_}.get(name, np.float64), name
        bad = other_bytes(got[name], want)
        err = error(name, got[name], want)
        if GPU and name not in DISCRETE:
            bad = err > at_least(LIMIT.get(name, 0.0))
        elif mode == "plain" and name in PLAIN_HIGH:
            bad &= ~(high & (err <= PLAIN_HIGH[name]))
        elif mode != "plain" and name not in EXACT:
            # a zero must have the sign of the record
            bad &= (err > LIMIT[name]) | ((want == 0) & (got[name] == 0))
        if bad.any():
            i = int(np.argmax(np.where(bad, err, -1.0)))
            wrong[name] = (f"{int(bad.sum())} cases, first of the largest: case {i} ({group[i]}), "
                           f"{got[name][i]!r} is not {want[i]!r}, error {err[i]:.2e}")
    assert not wrong, f"{tag} {mode}: {wrong}"


def test_the_record_reaches_both_sides_of_each_rule(cases):
    """Each group must hold cases on both sides of its rule. Without them the test above proves less."""
    d = {k[4:]: v for k, v in cases.items() if k.startswith("dt1_")}
    group = d["group"]
    assert set(np.unique(d["out_phase"])) == set(range(7))
    pairs = set(zip(d["in_alt"][group == "phase"], d["in_vs"][group == "phase"]))
    for feet in (75, 1000, 10000):
        for rate in (150, -150):
            for h in (np.nextafter(feet * FT, 0), feet * FT, np.nextafter(feet * FT, 1e9)):
                for v in (np.nextafter(rate * FPM, -99), rate * FPM, np.nextafter(rate * FPM, 99)):
                    assert (h, v) in pairs
    assert (d["in_alt"] == 35000 * FT).any() and (d["in_alt"] == 11000.0).any()
    assert ((d["out_phase"] == perf.GD) & (d["in_tas"] < 10)).any()
    for tag in ("dt1", "dt5"):
        g, sel = cases[f"{tag}_group"], cases[f"{tag}_out_altsel"]
        for name in ("capture_vs", "capture_tgt", "capture_ground", "capture_vsmax", "capture_vminto"):
            assert set(np.unique(sel[g == name])) == {0.0, 1.0}, (tag, name)
        assert (cases[f"{tag}_out_tgt_vs"] < 0).any()
        vs = cases[f"{tag}_out_vs"]
        assert ((vs == 0) & np.signbit(vs)).any() and ((vs == 0) & ~np.signbit(vs)).any()


def test_a320_vertical_values_match_bluesky(golden, cases):
    d, v = golden("primitives2.npz"), perf.A320_VERTICAL
    for name, value in dict(vminap=v.vmin_ap, vmaxap=v.vmax_ap, cd0_ld=v.cd0_ld, k_ld=v.k_ld,
                            vminto=v.vminto, vsmax=v.vsmax, hmax=v.hmax).items():
        assert float(d[f"perf_{name}"][0]) == value, name
    assert float(cases["vsdef"][0]) == v.vs_default


@pytest.mark.parametrize("mode", ["plain", "jit"])
def test_vertical_speed_command(cases, mode):
    """The selected altitude has a limit with ``jit`` (round-off of ``alt + vs * 3600``)."""
    f = kinematics.vertical_speed_command
    f = f if mode == "plain" else jax.jit(f, static_argnums=2)
    alt, action = jnp.asarray(cases["act_alt"]), jnp.asarray(cases["act_action"])
    selalt, selvs = (np.asarray(v) for v in f(alt, action, float(cases["act_scale"])))
    level = cases["act_selvs"] == 0.0
    assert level.any() and (~level).any() and (cases["act_selalt"][~level] == 0.0).any()
    assert np.array_equal(selvs == 0.0, level)
    if not GPU:
        assert not other_bytes(selvs, cases["act_selvs"]).any()
        assert not other_bytes(selalt, cases["act_selalt"])[level].any()
    diff = np.abs(selalt - cases["act_selalt"])
    assert diff.max() <= at_least(0.0 if mode == "plain" else LIMIT["command"]), diff.max()


@pytest.mark.parametrize("mode", ["plain", "jit"])
def test_divide_and_round(mode):
    """A division by a constant that ``jit`` does not change, and ``np.round(x, 6)``."""
    f = (lambda g: g) if mode == "plain" else jax.jit
    x = np.random.default_rng(3).uniform(0, 11060, 200_000)
    assert not other_bytes(f(kinematics.round_altitude)(jnp.asarray(x)), np.round(x, 6)).any()
    h = np.concatenate([np.arange(0.0, 11061.0), x])
    assert not other_bytes(f(lambda v: aero.divide(v, FT))(jnp.asarray(h)), h / FT).any()
    assert bool(f(lambda v: aero.divide(v, FT) >= 10000)(jnp.asarray(3048.0)))


# --------------------------------------------------------------------------
# level flight: the function for vertical motion against ``substep``
# --------------------------------------------------------------------------
LEVEL = {"ground": (0.0, dict(ground=True)), "350 m": (350.0, {}), "10,000 m": (10000.0, dict(phase=perf.CR))}
# Approved by the user on 2026-12-30 (D43). Measured: plain JAX 0 (same bits), ``jit`` 8.4e-14 (CAS on the ground).
LEVEL_LIMIT = {"plain": 0.0, "jit": 9e-13}


def level_errors(name, mode):
    """Give the relative differences of both functions for 2,000 aircraft in level flight."""
    h, choice = LEVEL[name]
    rng, n = np.random.default_rng(8), 2000
    lo, hi = (20.0, 100.0) if name == "ground" else (90.0, 240.0)
    ac = kinematics.create(*(jnp.asarray(rng.uniform(a, b, n)) for a, b in
                             ((48, 56), (0, 8), (0, 360), (100, 160))), h)
    ac = ac._replace(tas=jnp.asarray(rng.uniform(lo, hi, n)), ax=jnp.asarray(rng.uniform(-1, 1, n)),
                     ap_trk=jnp.asarray(rng.uniform(-180, 360, n)), selspd=jnp.asarray(rng.uniform(50, 180, n)))
    f = (lambda g: g) if mode == "plain" else jax.jit
    old, old_aux = f(lambda a: kinematics.substep(a, 1.0, h, **choice))(ac)
    new, aux = f(lambda a: kinematics.substep_vertical(a, 1.0))(ac)
    assert np.all(np.asarray(aux.phase) == {"ground": perf.GD, "350 m": perf.NA, "10,000 m": perf.CR}[name])
    assert not np.any(np.asarray(aux.altsel))
    for field in ("alt", "vs", "selalt", "selvs"):
        assert not other_bytes(getattr(new, field), getattr(old, field)).any(), field
    pairs = {k: (getattr(new, k), getattr(old, k)) for k in ("lat", "lon", "hdg", "tas", "cas", "ax", "distflown")}
    pairs.update({k: (getattr(aux.perf, k), getattr(old_aux.perf, k)) for k in perf.Perf._fields})
    pairs.update({k: (getattr(aux, k), getattr(old_aux, k)) for k in ("ap_tas", "tgt_tas", "tgt_hdg")})
    floor = {"thrust": 1e4, "fuelflow": 0.1, "ax": 0.5, "hdg": 1.0}
    out = {}
    for k, (a, b) in pairs.items():
        a, b = np.asarray(a), np.asarray(b)
        out[k] = float((np.abs(a - b) / np.maximum(np.abs(b), floor.get(k, 1e-300))).max())
    return out


@pytest.mark.parametrize("mode", ["plain", "jit"])
@pytest.mark.parametrize("name", LEVEL)
def test_level_flight_is_that_of_substep(name, mode):
    worst = level_errors(name, mode)
    over = {k: v for k, v in worst.items() if v > at_least(LEVEL_LIMIT[mode])}
    assert not over, f"{name} {mode}: relative differences {over}, limit {LEVEL_LIMIT[mode]}"


def test_float32_stays_float32(cases):
    x = {k: jnp.asarray(cases[f"dt1_in_{k}"], jnp.float32) for k in INPUTS}
    zero = jnp.zeros_like(x["lat"])
    new, aux = jax.jit(kinematics.substep_vertical)(kinematics.Aircraft(**x, cas=zero, distflown=zero))
    selected = kinematics.vertical_speed_command(new.alt, zero + 0.5, 12.5)
    for value in jax.tree_util.tree_leaves((new, aux, selected)):
        assert value.dtype in (jnp.float32, jnp.int32, jnp.bool_)
        assert bool(jnp.all(jnp.isfinite(value)))
    assert aux.phase.dtype == jnp.int32 and aux.altsel.dtype == jnp.bool_
