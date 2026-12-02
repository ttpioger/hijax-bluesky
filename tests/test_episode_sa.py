"""Tests 3 and 4 for SA: replay of the 9 recorded single-agent episodes of BlueSky.

One episode has one agent and 10 intruders on routes. Only the scenario and
the actions of the agent come from the record. The 9 episodes use 3 scenarios
(3 seeds, 3 policies): 30 different routes, 17 different switches to a next
waypoint, and the end of all 30 routes in the "random" episodes (3000 s).

- Test 3 (names without a prefix and names ``agent/...``): the agent state, the
  eight counters, the reward, the end flags, the time.
- Test 4 (names ``intruder/...``): the intruder state, the route flag
  (``swlnav``) and the active waypoint. The route values are compared from
  second 1 (BlueSky runs ``ADDWPT`` at the start of the first second).

Modes (see ``replay_sa``): "second" compares each second, "jit" compares at the
end of each decision, "eager" is plain JAX and compares each second (slow, one
episode runs by default; all with ``uv run pytest -q -m slow``).

All counters, flags, route flags and active waypoints must be equal. The state
can differ by round-off. The limits below are about 10 times the largest
difference measured on 2026-12-02 (jax 0.12.1, CPU, float64), 9 episodes.

Measured, "eager": the agent has the same bits as BlueSky (state, performance
values, reward). Intruders: heading and selected track 6.6e-11 deg, longitude
4.3e-12 deg, all other values the same bits.

Measured, "second" and "jit". Agent: latitude 5.7e-14 deg, longitude 2.6e-14 deg,
heading 1.1e-12 deg, TAS 2.4e-12 m/s, CAS 2.8e-12 m/s, acceleration 2.1e-14 m/s2,
distance flown 4.7e-10 m, reward 3.6e-15, total reward 4.6e-13. Intruders:
latitude 2.5e-11 deg, longitude 4.8e-11 deg, heading 1.0e-9 deg, TAS 4.6e-13 m/s,
distance flown 5.8e-11 m.

Measured again on 2026-12-02 after ``geo.qdrdist`` became the mirror of the
compiled BlueSky function (the one that BlueSky calls): the same numbers. The
bearing formula of the two functions is the same; only the distance differs,
and no switch second changed.

The intruder heading differs more than the agent heading. Cause (measured): the
bearing to a waypoint (``geo.qdrdist``) subtracts two nearly equal numbers when
the aircraft is near the waypoint, so round-off grows there. At the end of the
route the aircraft keeps that track.
"""

from pathlib import Path

import pytest

from backend import at_least

from replay import METRIC_FIELDS
from replay_sa import replay_sa

EPISODES = sorted(p.name for p in (Path(__file__).parent / "golden").glob("sa_*.npz"))
EXACT = METRIC_FIELDS + ["alive", "time", "terminated", "truncated", "episode_end",
                         "intruder/counters", "intruder/end_flags", "intruder/swlnav",
                         "intruder/actwp_lat", "intruder/actwp_lon"]
EAGER_DEFAULT = "sa_seed0_straight.npz"


def _limits(agent, intruder, **other):
    return {**{f"agent/{k}": v for k, v in agent.items()},
            **{f"intruder/{k}": v for k, v in intruder.items()}, **other}


_ANGLE = ("hdg", "trk", "ap_trk", "tgt_hdg")
_SPEED = ("tas", "gs", "cas", "ap_tas", "tgt_tas")
_COMPILED = _limits(
    agent={**dict.fromkeys(_ANGLE, 1e-11), **dict.fromkeys(_SPEED, 3e-11), "selspd": 2e-11,
           "lat": 6e-13, "lon": 3e-13, "ax": 2e-13, "axmax": 3e-13, "fuelflow": 1.5e-13,
           "distflown": 5e-9},
    intruder={**dict.fromkeys(_ANGLE, 1e-8), **dict.fromkeys(_SPEED, 5e-12),
              "lat": 2.5e-10, "lon": 5e-10, "ax": 2.5e-14, "axmax": 5e-14, "fuelflow": 1.5e-14,
              "distflown": 6e-10},
    reward=4e-14, total_reward=5e-12)
LIMITS = {
    "eager": _limits(agent={}, intruder={**dict.fromkeys(_ANGLE, 7e-10), "lon": 5e-11}),
    "second": _COMPILED,
    "jit": _COMPILED,
}


def test_nine_episodes():
    assert len(EPISODES) == 9


CASES = [pytest.param(name, mode, id=f"{name}-{mode}") for mode in ("second", "jit")
         for name in EPISODES] + [
    pytest.param(name, "eager", id=f"{name}-eager",
                 marks=() if name == EAGER_DEFAULT else pytest.mark.slow) for name in EPISODES]


@pytest.mark.parametrize("name, mode", CASES)
def test_replay_against_bluesky(golden, name, mode):
    tally = replay_sa(golden(name), mode)
    assert set(EXACT) <= set(tally.unequal), "a comparison did not run"
    unequal = {k: v for k, v in tally.unequal.items() if v}
    assert not unequal, f"{mode}: number of unequal values: {unequal}"
    limits = LIMITS[mode]
    limit = lambda k: at_least(limits.get(k, 0.0))
    over = {k: f"{v:.3e} (limit {limit(k):.1e})" for k, v in tally.worst.items() if v > limit(k)}
    assert not over, f"{mode}: largest differences above the limit: {over}"
