# hijax-bluesky

A simulator in JAX for the BlueSky competition task (single agent and multi agent).
The goal is the same flights as the BlueSky Gym competition environments, much faster.

**Status (2026-12-02): work in progress.** The multi-agent simulator, the batched API and a
PettingZoo wrapper exist. Not done: intruder routes (single agent), speed benchmark, GPU test.

## Scope

- In: aircraft motion, commands, speed limits, score metrics, goal capture, episode end.
- Out: reward, observation, lidar, shield, networks, training code. Each team writes its own.
- Optional, in `hijax_bluesky.extras`: the default reward and the default observation of the
  competition environment, and a PettingZoo wrapper. The core does not use them.

## Install

```
uv sync                    # simulator: jax and numpy
uv sync --extra scenario   # adds shapely for the scenario generator
uv sync --extra wrappers   # adds gymnasium, pettingzoo and shapely for the PettingZoo wrapper
uv sync --extra gpu        # NVIDIA build of jax (not tested yet)
uv run pytest
```

Python 3.13 or newer. BlueSky is not necessary: the tests read recorded BlueSky
data in `tests/golden/`.

## Use

One episode (`env.py`). All aircraft are agents. An action is `[N, 2]` in [-1, 1]
(column 0 = heading, column 1 = speed). One step is one decision (10 s).

```python
from functools import partial
import jax
from hijax_bluesky import env, scenario_np
from hijax_bluesky.types import EnvParams

params = EnvParams()
sc = scenario_np.to_arrays(scenario)              # padded arrays of a scenario_gen.Scenario
step = jax.jit(partial(env.step, params=params))  # bind params before jit
state = env.reset(sc, params)
state, events, done = step(state, sc, action)
```

Many episodes (`batch.py`). A pool is a stack of scenarios. A reset inside `jit` draws one
scenario of the pool, because the generator runs in NumPy.

```python
from hijax_bluesky import batch

pool = scenario_np.stack([scenario_np.to_arrays(s) for s in scenarios])
bstep = jax.jit(partial(batch.step, params=params))
b = batch.reset(jax.random.split(jax.random.key(0), 1024), pool, params)
b, final, events, done = bstep(b, pool, action)   # action: [B, N, 2]
```

- Where `done.episode` is True, `b` holds a new episode at time 0. `final` holds the state
  before that reset. Compute a reward or a last observation from `final`.
- `batch.scenario_of(pool, b.scenario_id)` gives the scenario of each episode.
- Give a new action array at each call. Do not change a NumPy array in place after you gave it
  to a `jit` function and before you read the result. The result can be wrong.

PettingZoo wrapper (`extras/zoo.py`, extra `wrappers`): `CompetitionZooEnv` has the agent names,
spaces, observation keys, reward, end flags and info keys of the competition environment.
It has no rendering. It is for tests and small experiments, not for speed.

## Scenario generator

`hijax_bluesky.scenario_gen.make_generator(mode, ...)` gives a generator.
It uses NumPy and shapely, not JAX.

| Mode | Use |
|---|---|
| `"competition"` | The same scenario as the competition environment for the same seed (bit-identical). Use it for each comparison with competition results. |
| `"paper"` | Scenarios without the known defects of the competition scenarios. A seed gives a different scenario than in mode "competition". |

Rules of mode "paper" (default values):

- Areas do not overlap. Each area keeps 5 NM to each other area and to the sector edge.
- Each start and each goal is outside all areas.
- A path from each start to its goal exists that does not cross an area.
  It keeps 2.5 NM to the areas and to the sector edge.
- Goals of different agents keep 10 NM (multi agent).
- Each intruder spawn point keeps 10 NM to the agent start (single agent).
- Intruder speeds are inside the A320 limits: 120 to 163 m/s (calibrated airspeed).

Defects of mode "competition", counted over 500 seeds (number of scenarios):

| Defect | Single agent | Multi agent (10) | Mode "paper" |
|---|---|---|---|
| Areas overlap | 482 | 482 | 0 |
| Area nearer than 5 NM to the sector edge | 337 | 337 | 0 |
| A start inside an area | 1 | 14 | 0 |
| A goal inside an area | 0 | 14 | 0 |
| No clear path from a start to its goal | 8 | 43 | 0 |
| Two goals nearer than 10 NM | - | 444 | 0 |
| Intruder spawn nearer than 10 NM to the agent start | 178 | - | 0 |
| Intruder spawn nearer than 5 NM (loss of separation at time 0) | 50 | - | 0 |
| An intruder speed above 163 m/s | 482 | - | 0 |

### Limits of mode "paper"

- 82 of 500 scenarios (16 %) have fewer than 5 areas (mean 4.83). The generator
  gives up on an area after 100 failed placements, as the reference generator does.
- The straight line from a start to its goal can still cross an area. The rule is
  only that a path around the areas exists, with 2.5 NM clearance.
- "A path exists" is a geometric check of the free space with shapely. No flight has tested it.
- Areas can still be thin slivers and can be non-convex.
- Mode "paper" is not the competition task. Mark each comparison with competition
  results as "not matched".

Figures: `uv run python scripts/plot_scenarios.py --kind sa` (or `ma`) writes
`docs/figures/scenarios_*_competition_vs_paper.png`.

## Fidelity to BlueSky

Reference: bluesky-gym branch `clean` (commit eea6d71), bluesky-simulator 1.1.1, openap 2.5.0.

| Test | Result (2026-12-02, CPU, float64) |
|---|---|
| Distance, bearing, speed conversions, A320 speed limits | Same bits as BlueSky in plain JAX. With `jit`: round-off, at most 2.9e-12 m/s and 5.7e-14 NM. |
| Point in polygon | 72,000 points in 36 polygons, 0 differences. This includes points on vertices and edges. |
| Scenario generator, mode "competition" | Bit-identical to 7 recorded BlueSky scenarios. |
| One second of flight, 77 aircraft, 120 s | Same bits as BlueSky in plain JAX. With `jit`: round-off (true airspeed 1.5e-12 m/s, heading 1.3e-13 deg). |
| 12 multi-agent episodes (up to 3000 s) | Counters, alive mask, end flags and time are equal. With `jit` the state differs by round-off: at most 3.6e-13 deg in position, 1.4e-11 deg in heading, 9.8e-12 m/s in speed. |
| `vmap` against a loop; batch with auto-reset against a loop | Same bits. |
| More padding (aircraft, areas, vertices) | Same bits for the real aircraft. |
| A finished aircraft or a padding aircraft | No effect on the other aircraft (same bits). |
| PettingZoo wrapper | It passes the PettingZoo API check. Three recorded BlueSky episodes replayed through the wrapper: equal end flags and counters; reward within 1e-13. |
| Observations of the wrapper, 12 episodes | Same agents as BlueSky in each record. Values agree to round-off: at most 4.7e-12 (bearing to a sector point); distances and positions below 2e-13. |

Not tested yet: intruder routes (single agent), float32, GPU. The wrapper was tested with
gymnasium 1.4.0 and pettingzoo 1.28.0; the reference environment uses 1.2.3 and 1.26.1.

## Golden data

`scripts/record_golden.py` records the data in `tests/golden/` from BlueSky. It needs
the reference repo and its environment. See the text at the top of the script.
