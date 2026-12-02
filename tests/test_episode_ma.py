"""Test 3 for MA: replay of the 12 recorded multi-agent episodes of BlueSky.

Only the scenario and the actions come from the record. The replay uses the
default padded sizes (20 aircraft, 8 areas, 8 vertices, 16 sector vertices).

- "eager": plain JAX, second by second. Each second is compared: the state, the
  values of the performance model, the eight counters, the alive mask. The
  reward and the end flags are compared at each decision. All values have the
  same bits as BlueSky, with two measured exceptions (2026-12-02): the longitude
  (2.8e-17 deg, one episode) and the reward (9.9e-18, three episodes). Cause:
  ``sin`` of JAX and of NumPy differ by one unit in the last place at some
  inputs (``arctan2`` was not checked). The limits are about 10 times these values.
  The eager replay is slow (20 to 70 s per episode). Only one episode runs by
  default. Run all with ``uv run pytest -q -m slow``.
- "jit": ``jit`` of ``env.step`` (``lax.scan``). The comparison is at the end of
  each decision. Counters, alive mask and end flags must be equal. The state can
  differ by round-off. The limits below are about 10 times the largest
  difference measured on 2026-12-02 (jax 0.12.1, CPU) on the 12 episodes
  (up to 3000 s): latitude 2.7e-13 deg, longitude 3.6e-13 deg, heading 1.4e-11 deg,
  TAS 9.8e-12 m/s, CAS 9.7e-12 m/s, acceleration 2.2e-16 m/s2, distance flown
  1.0e-8 m, reward 7.5e-15, total reward 4.6e-13.
"""

from pathlib import Path

import pytest

from backend import at_least

from replay import METRIC_FIELDS, replay

EPISODES = sorted(p.name for p in (Path(__file__).parent / "golden").glob("ma_*.npz"))
EXACT = METRIC_FIELDS + ["alive", "time", "terminated", "truncated", "episode_end"]
EAGER_LIMIT = {"lon": 3e-16, "reward": 1e-16, "total_reward": 1e-16}
EAGER_DEFAULT = "ma_n10_seed1_straight.npz"
JIT_LIMIT = {
    "lat": 3e-12, "lon": 4e-12, "hdg": 1.5e-10, "trk": 1.5e-10, "tas": 1e-10, "gs": 1e-10,
    "cas": 1e-10, "ax": 2e-15, "selspd": 1e-10, "ap_trk": 1.5e-10, "distflown": 1e-7,
    "reward": 1e-13, "total_reward": 5e-12,
}


def test_twelve_episodes():
    assert len(EPISODES) == 12


CASES = [pytest.param(name, "jit", id=f"{name}-jit") for name in EPISODES] + [
    pytest.param(name, "eager", id=f"{name}-eager",
                 marks=() if name == EAGER_DEFAULT else pytest.mark.slow) for name in EPISODES]


@pytest.mark.parametrize("name, mode", CASES)
def test_replay_against_bluesky(golden, name, mode):
    tally = replay(golden(name), mode)
    assert set(EXACT) <= set(tally.unequal), "a comparison did not run"
    unequal = {k: v for k, v in tally.unequal.items() if v}
    assert not unequal, f"{mode}: number of unequal values: {unequal}"
    limits = EAGER_LIMIT if mode == "eager" else JIT_LIMIT
    limit = lambda k: at_least(limits.get(k, 0.0))
    over = {k: f"{v:.3e} (limit {limit(k):.1e})" for k, v in tally.worst.items() if v > limit(k)}
    assert not over, f"{mode}: largest differences above the limit: {over}"
