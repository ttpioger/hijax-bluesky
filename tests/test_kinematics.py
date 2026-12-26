"""Test 2: one second of flight against BlueSky (``golden/onestep.npz``).

77 aircraft fly 120 seconds with heading and speed commands. Each check runs
two times: plain JAX and ``jit``.

- "one second": each second starts from the BlueSky state. This finds an error
  in the formulas.
- "rollout": only the first state and the commands come from BlueSky. This
  shows how a difference grows in 120 seconds.

Plain JAX must give the same bits as BlueSky. ``jit`` can differ by round-off.
The limits below are about 10 times the largest difference measured in the
rollout on 2026-12-02 (jax 0.12.1, CPU): TAS 1.5e-12 m/s, CAS 8.5e-13 m/s,
acceleration 8.7e-15 m/s2, heading 1.3e-13 deg, longitude 8.9e-16 deg,
latitude 0, distance flown 4.6e-11 m, drag 5.3e-10 N, maximum thrust 4.1e-10 N,
thrust 6.3e-10 N, fuel flow 5.1e-15 kg/s. The differences of the "one second"
check are smaller or equal.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from backend import at_least
from hijax_bluesky import constants, kinematics, perf

STATE = ["lat", "lon", "hdg", "tas", "cas", "ax", "selspd", "ap_trk", "distflown"]
AUX = {
    "drag": lambda a: a.perf.drag,
    "max_thrust": lambda a: a.perf.max_thrust,
    "thrust": lambda a: a.perf.thrust,
    "fuelflow": lambda a: a.perf.fuelflow,
    "axmax": lambda a: a.perf.axmax,
    "ap_tas": lambda a: a.ap_tas,
    "tgt_hdg": lambda a: a.tgt_hdg,
    "tgt_tas": lambda a: a.tgt_tas,
}
# BlueSky fields that are copies of a state field when there is no wind
COPIES = {"gs": "tas", "trk": "hdg"}

JIT_LIMIT = {
    "lat": 0.0, "lon": 1e-14, "hdg": 1e-12, "trk": 1e-12, "tas": 1e-11, "gs": 1e-11,
    "cas": 1e-11, "ax": 1e-13, "selspd": 0.0, "ap_trk": 0.0, "distflown": 1e-9,
    "drag": 1e-8, "max_thrust": 1e-8, "thrust": 1e-8, "fuelflow": 1e-13, "axmax": 1e-13,
    "ap_tas": 1e-11, "tgt_hdg": 0.0, "tgt_tas": 1e-11,
}


@pytest.fixture(scope="module")
def one(golden):
    return golden("onestep.npz")


@pytest.fixture(params=["eager", "jit"])
def mode(request):
    return request.param


def state_at(d, k):
    alt = jnp.asarray(d["alt"][k])           # level flight: the vertical speeds are 0
    return kinematics.Aircraft(*[jnp.asarray(d[name][k]) for name in STATE],
                               alt=alt, vs=jnp.zeros_like(alt), selalt=alt, selvs=jnp.zeros_like(alt))


def give_commands(ac, d, k):
    """Apply the command text values that BlueSky got before second k + 1."""
    h, s = d["cmd_hdg"][k], d["cmd_spd_kts"][k]
    return ac._replace(ap_trk=jnp.where(np.isnan(h), ac.ap_trk, h),
                       selspd=jnp.where(np.isnan(s), ac.selspd, s * constants.KTS))


def largest_differences(d, mode, rollout):
    step = kinematics.substep if mode == "eager" else jax.jit(kinematics.substep)
    seconds = d["cmd_hdg"].shape[0]
    worst = dict.fromkeys(JIT_LIMIT, 0.0)
    ac = state_at(d, 0)
    for k in range(seconds):
        if not rollout:
            ac = state_at(d, k)
        ac, aux = step(give_commands(ac, d, k))
        got = {name: getattr(ac, name) for name in STATE}
        got.update({name: get(aux) for name, get in AUX.items()})
        got.update({name: got[src] for name, src in COPIES.items()})
        for name, value in got.items():
            value = np.asarray(value)
            assert value.dtype == np.float64, f"{name}: dtype is {value.dtype}"
            worst[name] = max(worst[name], float(np.abs(value - d[name][k + 1]).max()))
    return worst


@pytest.mark.parametrize("rollout", [False, True], ids=["one second", "rollout"])
def test_substep_against_bluesky(one, mode, rollout):
    assert float(one["simdt"]) == constants.SIM_DT
    assert bool(one["alive"].all()) and np.all(one["alt"] == constants.ALTITUDE)
    worst = largest_differences(one, mode, rollout)
    limit = lambda name: at_least(0.0 if mode == "eager" else JIT_LIMIT[name])
    over = {name: f"{diff:.3e} (limit {limit(name):.1e})"
            for name, diff in worst.items() if diff > limit(name)}
    assert not over, f"{mode}: largest differences above the limit: {over}"


def test_perf_constants_match_bluesky(one):
    p = perf.A320
    for field, key in [("mass", "mass"), ("sref", "Sref"), ("engnum", "engnum"),
                       ("engthrmax", "engthrmax"), ("cd0", "cd0_clean"), ("k", "k_clean"),
                       ("cd0", "cd0"), ("k", "k"), ("ff_a", "ff_coeff_a"), ("ff_b", "ff_coeff_b"),
                       ("ff_c", "ff_coeff_c"), ("vmin_cas", "vminer"), ("vmax_cas", "vmaxer"),
                       ("mmo", "mmo")]:
        assert np.all(one[f"perf_{key}"] == getattr(p, field)), key
    assert np.all(one["bankdef"] == np.radians(constants.BANK_DEFAULT_DEG))
    assert np.all(one["turnphi"] == 0.0)
    assert np.all(one["phase"] == 0.0)
    assert np.all(one["vmin"] == p.vmin_cas) and np.all(one["vmax"] == p.vmax_cas)


def test_create_against_bluesky(one):
    ac = kinematics.create(one["lat"][0], one["lon"][0], one["hdg"][0], one["cas"][0])
    for name in STATE:
        assert np.abs(np.asarray(getattr(ac, name)) - one[name][0]).max() <= at_least(0.0), name


def test_first_second_uses_the_new_axmax(one):
    """BlueSky holds 2.37 m/s2 after the creation, but the first step does not use it."""
    assert np.all(one["axmax"][0] == 2.37)
    _, aux = kinematics.substep(state_at(one, 0))
    assert np.abs(np.asarray(aux.perf.axmax) - one["axmax"][1]).max() <= at_least(0.0)
    assert float(one["axmax"][1].max()) < 2.37


def test_axmax_lower_limit():
    """The maximum acceleration is never below 0.5 m/s2."""
    pf = perf.update(jnp.asarray([400.0]), jnp.asarray([0.0]), constants.ALTITUDE)
    assert float(pf.max_thrust[0] - pf.drag[0]) < 0.5 * perf.A320.mass
    assert float(pf.axmax[0]) == 0.5


EPISODES = sorted(p.name for p in (Path(__file__).parent / "golden").glob("[ms]a_*.npz"))


@pytest.mark.parametrize("name", EPISODES)
def test_action_commands_against_episodes(golden, mode, name):
    """The selected track and speed one second after each action of the recorded episodes.

    Largest ``jit`` difference measured on 2026-12-02: track 1.1e-13 deg, speed 5.7e-14 m/s.
    """
    d = golden(name)
    actions = d["actions"]
    if actions.ndim == 2:            # SA: one agent, aircraft 0
        actions = actions[:, None, :]
    n = actions.shape[1]
    start = d["decision_start_second"].astype(int)
    keep = start + 1 < d["hdg"].shape[0]
    start, actions = start[keep], actions[keep]
    f_hdg, f_spd = kinematics.heading_command, kinematics.speed_command
    if mode == "jit":
        f_hdg, f_spd = jax.jit(f_hdg), jax.jit(f_spd)
    params = json.loads(str(d["meta"]))["params"]
    assert params["d_heading"] == constants.D_HEADING and params["d_speed"] == constants.D_SPEED
    ok = d["alive"][start, :n] & d["alive"][start + 1, :n] & ~np.isnan(actions[..., 0])
    assert ok.sum() > 0
    trk = np.asarray(f_hdg(np.nan_to_num(d["hdg"][start, :n]), np.nan_to_num(actions[..., 0])))
    spd = np.asarray(f_spd(np.nan_to_num(d["cas"][start, :n]), np.nan_to_num(actions[..., 1])))
    diff_trk = np.abs(trk - d["ap_trk"][start + 1, :n])[ok]
    diff_spd = np.abs(spd - d["selspd"][start + 1, :n])[ok]
    limit_trk = limit_spd = at_least(0.0 if mode == "eager" else 1e-12)
    assert diff_trk.max() <= limit_trk, f"selected track: {diff_trk.max():.3e}"
    assert diff_spd.max() <= limit_spd, f"selected speed: {diff_spd.max():.3e}"


def test_float32_stays_float32():
    f32 = lambda *v: jnp.asarray(v, dtype=jnp.float32)
    ac = kinematics.create(f32(52.0, 52.1), f32(4.0, 4.1), f32(10.0, 200.0), f32(150.0, 120.0))
    ac = ac._replace(ap_trk=kinematics.heading_command(ac.hdg, f32(0.5, -1.0)),
                     selspd=kinematics.speed_command(ac.cas, f32(-1.0, 1.0)))
    new, aux = jax.jit(kinematics.substep)(ac)
    for value in jax.tree_util.tree_leaves((new, aux)):
        assert value.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(value)))
