# hijax-bluesky

A simulator in JAX for the BlueSky competition task (single agent and multi agent).
The goal is the same flights as the BlueSky Gym competition environments, much faster.

**Status (2027-01-01): the port of the competition task is complete (2026-12-03). The
other BlueSky Gym environments are ported, with their pictures (see "Pictures, videos and flight files"): plan_waypoint, static_obstacle, sector_cr (single
agent and multi agent), horizontal_cr, merge, descent and vertical_cr are ported as tasks (see
"Tasks"; each is also checked on a GPU and on a CPU with AVX-512). Since 2027-01-01 a BlueSky Gym
script runs after a change of its import lines (see "Use it as BlueSky
Gym").** The simulator (multi agent, and single agent
with intruders on routes), the batched API, a PettingZoo wrapper, a Gymnasium wrapper and a
batched environment with observation and reward exist. Checked against BlueSky in float64 on
a CPU and on a GPU. License: GNU LGPL v3 (see "License").

## TL;DR

- **What:** the BlueSky competition task (single agent and multi agent, A320, one altitude) as
  pure JAX functions. Thousands of episodes run at once on a GPU, with auto-reset.
- **Same flights as BlueSky:** in float64, on 21 recorded episodes of up to 3000 s, all
  counters, end flags and times are equal. The state differs by round-off only (see
  "Largest measured difference to BlueSky"). float32 is faster but its flights drift.
- **Speed:** the flight is 55 to 115 times faster than BlueSky on one laptop CPU. On a GPU
  (RTX PRO 6000) the full step with observation and reward gives 0.5 to 1.4 million decisions
  per second in float64 (one decision = 10 simulated seconds).
- **Five ways to use it:**
  - `hijax_bluesky.gym` and `hijax_bluesky.zoo`: the ids, classes and calls of BlueSky Gym. Start here
    if you have BlueSky Gym code.
  - `env.step` / `batch.step`: the flight only. You write the observation and the reward.
  - `extras/batch_env.py`: the batch with the reference observation and reward, pure JAX,
    for training on a GPU (see "Training on a GPU").
  - `extras/vector_env.py` (Gymnasium `VectorEnv`, single agent) and `extras/sb3_env.py`
    (Stable-Baselines3 `VecEnv`, single agent and multi agent) on the batch, for a policy in
    PyTorch or a standard RL library. Their speed is not measured yet.
  - `extras/zoo.py`, `extras/gymnasium_env.py`: wrappers with the interface of the reference
    environments, for tests and small experiments.
- **Tasks:** a task (`tasks/base.py`) is one environment as a scenario generator in NumPy and
  pure JAX functions with fixed array sizes. The wrappers work with each task. Tasks today: the
  competition, plan_waypoint, static_obstacle, sector_cr (single agent, multi agent),
  horizontal_cr, merge, descent and vertical_cr. See "Tasks".
- **Pictures:** `render_mode="human"` (a window) and `"rgb_array"` show what BlueSky Gym shows. A flight can be saved in
  a file, flown again with the same bits, and written as MP4 or GIF on a computer without a screen.
- **Not in it:** lidar, shield, networks, training code, other aircraft types, wind.
  Altitude changes exist in descent and vertical_cr only.
- **Tests:** 830 pass on a laptop CPU, 0 failed, and the 90 slow tests pass too (2027-01-01, `results/p7_final_check.txt`). The code of
  the steps P6 and P7 (`hijax_bluesky.gym`, `hijax_bluesky.zoo`, `hijax_bluesky.render`) did not run on a GPU or on a CPU with AVX-512
  yet. Before P6: 615 passed on a laptop CPU, 0 failed (2026-12-31, run in two parallel parts,
  `results/tests_laptop_cpu_2026-12-31_judge2.txt`); the 25 slow tests of descent and vertical_cr pass too. Before these two tasks: 464 passed on a laptop CPU (2026-12-28, run in four parallel parts, log in
  `results/tests_laptop_cpu_2026-12-28_p4_o15.txt`). On DAIC with the tests of commit c9bc1d4
  (before the drift check and the AVX-512 rule of 2026-12-27):
  CPU of the login node 364 passed, 4 skipped, 0 failed; Tesla V100 (job 328937, node cor1)
  359 passed, 5 failed, 4 skipped. With earlier versions of the tests: NVIDIA A40 (job 328506)
  360 passed, 4 skipped, 0 failed; Tesla V100 (jobs 328588 and 328650, node cor1) 358 passed,
  5 failed, 4 skipped. The 5 failures are the same in each run on cor1, the scenario test: on
  that node the NumPy generator gives 3 scenarios that differ by 7.1e-15 deg (1 ulp, unit in
  the last place), on its CPU too. Cause: NumPy uses AVX-512 on that CPU, and its `np.arcsin`
  gives 1 ulp more for one argument than on the laptop, where the records were made. BlueSky
  on that node gives the bits of the port on that node. Since 2026-12-27 the scenario test has
  a limit of 8e-14 where NumPy uses AVX-512 (`tests/backend.py`), and is exact elsewhere. With
  merge and this rule (commit 2073c27, job 333704, node gpu55, also a CPU with AVX-512):
  NVIDIA RTX PRO 6000 442 passed, 4 skipped, 0 failed. On a CPU with AVX-512 (commit 25ed8c4,
  job 347839, node gpu54, Intel Xeon 6724P): 454 passed, 4 skipped, 0 failed. An earlier run
  (commit c8f2bf6, job 334300, CPU of node gpu55) had 2 failures: speed conversion tests with
  NumPy input, 4.3e-12 m/s. These tests now use a JAX array, as the simulator does (O15 in
  `docs/DECISIONS.md`). The Stable-Baselines3 tests did not run on DAIC (the package is not in
  that environment).
  The 90 tests marked slow are not in the default run (`uv run pytest -m "slow or not slow"`).
  The all-update plain-JAX replays are covered by `scripts/measure_gym_tasks.py`; the default run
  includes the fast replay and decision tests. BlueSky is not necessary.

## Scope

- In: aircraft motion, commands, speed limits, intruder routes, score metrics, goal capture,
  episode end.
- Out: reward, observation, lidar, shield, networks, training code. Each team writes its own.
- Optional, in `hijax_bluesky.extras`: the default reward and the default observation of the
  competition environment, a PettingZoo wrapper (multi agent), a Gymnasium wrapper (single
  agent) and a batched environment with this observation and reward (`batch_env.py`). The
  core does not use them.

## Install

```
uv sync                    # simulator: jax and numpy
uv sync --extra scenario   # adds shapely for the scenario generator
uv sync --extra wrappers   # adds gymnasium, pettingzoo and shapely for the wrappers
uv sync --extra sb3        # adds stable-baselines3 and torch for extras/sb3_env.py (several GB)
uv sync --extra render     # adds Pillow: pictures (render_mode="rgb_array") and GIF
uv sync --extra window     # adds Pillow and pygame-ce: a window (render_mode="human")
uv sync --extra video      # adds Pillow and imageio-ffmpeg: MP4
uv sync --extra gpu        # NVIDIA build of jax (tested on the DAIC cluster)
uv sync --extra gpu --extra scenario   # for "Training on a GPU": the pool needs the generator
uv run pytest
```

Each `uv sync` installs only the extras that it names and removes the others. Name all the
extras that you need in one command.

The three picture extras are optional: all the rest works without them. `pygame-ce` and `pygame` (BlueSky Gym needs
it) have the same import name. Do not install both in one environment. The package `imageio-ffmpeg` brings its own
ffmpeg program, which has the GNU GPL v3 license. hijax-bluesky does not contain it and starts it as a separate program.

Python 3.13 or newer. BlueSky is not necessary: the tests read recorded BlueSky
data in `tests/golden/`.

## Use it as BlueSky Gym

Change the import lines of your script. Keep the rest.

```python
import gymnasium as gym
import hijax_bluesky.gym as bluesky_gym            # was: import bluesky_gym
from hijax_bluesky.zoo import sector_cr_v0         # was: from bluesky_zoo import sector_cr_v0

bluesky_gym.register_envs()
env = gym.make("MergeEnv-v0")
obs, info = env.reset(seed=3)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

| BlueSky Gym | hijax-bluesky |
|---|---|
| `import bluesky_gym` | `import hijax_bluesky.gym as bluesky_gym` |
| `import bluesky_gym.envs` | `import hijax_bluesky.gym.envs` |
| `from bluesky_gym.utils import logger` | `from hijax_bluesky.gym.utils import logger` (extra `sb3`) |
| `from bluesky_zoo import competition_v0, sector_cr_v0` | `from hijax_bluesky.zoo import competition_v0, sector_cr_v0` |

It needs the extras `scenario` and `wrappers`. The ids are `DescentEnv-v0`, `PlanWaypointEnv-v0`,
`HorizontalCREnv-v0`, `VerticalCREnv-v0`, `SectorCREnv-v0`, `StaticObstacleEnv-v0`, `MergeEnv-v0` and
`CompetitionEnv-v0`. `register_envs(namespace="hijax")` gives `hijax/MergeEnv-v0`, for a program that also
registers BlueSky Gym.

- **float64:** these classes always compute in float64. You need no JAX line, and the JAX setting of your
  program does not change. (The classes of `hijax_bluesky.extras` follow the setting of your program.)
- **Seeds:** `reset(seed=3)` gives the scenario that BlueSky has after `random.seed(3)` and
  `np.random.seed(3)`. The next `reset()` calls give its next scenarios. With no seed at all, the
  environment draws from the global `random` and `numpy.random`, as BlueSky Gym does. In BlueSky Gym itself
  `reset(seed=3)` does not fix the scenario, except in the competition: there you must seed the two global
  generators.
- **Step limit:** as in BlueSky Gym, in the registration. `gym.make(id, max_episode_steps=70)` changes it and
  -1 removes it. A class that you make directly (`MergeEnv()`) has no limit.
- **Many episodes at once:** `gym.make_vec("MergeEnv-v0", num_envs=64)` flies them as one batch.

Checked against BlueSky Gym (`tests/test_api.py`, records of `scripts/record_api.py`; float64, laptop CPU): ids,
limits, arguments, spaces, info keys; 3 episodes in a row for 3 seeds in 12 configurations, with the same
scenarios, end flags and counters. `scripts/compare_user_script.py` runs one script in both simulators, with
3 of its 51 lines changed (`results/p6_user_script.txt`): 17 of 18 episodes agree, and 1 shows the first
difference of this list.

What is different from BlueSky Gym:

- **plan_waypoint and descent after the step limit:** BlueSky Gym keeps the old aircraft when the step limit
  cuts an episode, also after `reset(seed=...)`. The next episode starts where that aircraft is. Here each
  episode starts with a new aircraft. An untrained policy in plan_waypoint meets this often.
- **Pictures:** see "Pictures, videos and flight files". `render_mode="rgb_array"` gives a picture in each environment.
  In BlueSky Gym `render()` gives a picture only in the competition. In the others it gives None or a `NotImplementedError`.
- **`gym.make_vec`** uses the batch. An episode starts again in the same step (`AutoresetMode.SAME_STEP`; the
  default of Gymnasium is `NEXT_STEP`), and a reset draws one of `n_scenarios` (256) scenarios. Scenario `k`
  is that of `reset(seed=pool_seed + k)`; `env.scenario_id` gives `k`. `vectorization_mode="sync"` has neither
  difference. The batch of the competition has no step limit argument, only `episode_time_limit`.
- **Types:** the reward is always a Python float and the end flags are bool. BlueSky Gym sometimes gives an
  integer. `faf_reached` (merge) is float64; BlueSky Gym gives int64.
- **Actions in float32, multi-agent sector_cr only:** BlueSky Gym multiplies them in float32, so a heading
  command can differ by 1e-6 deg. Actions in float64 agree.
- **Training:** in BlueSky Gym the learning library and the environment share the global `numpy.random`.
  After `reset(seed=...)` the environments here do not use it, so the scenarios of a long training differ.
- **Not here:** `WindFieldWrapper`, `NoisyObservationWrapper`, `bs.traf` and `bs.stack`.

Also read "Differences to BlueSky Gym" and `docs/BLUESKY_DIFFERENCES.md`.
Do you know the code of BlueSky? `docs/WHERE_IS_IT.md` gives the place of each part here.

## Pictures, videos and flight files

A window, as in BlueSky Gym (extra `window`): one picture at `reset` and one per simulator update (one step of the
simulator, 1 s or 5 s) in `step`, 120 pictures per second at most.

```python
env = gym.make("MergeEnv-v0", render_mode="human")
```

Record flights, then make a video (MP4: extra `video`; GIF: extra `render`). Recording needs no extra and no screen.

```python
from hijax_bluesky.render import FlightFile, Recorder, fly_again, save_video

env = Recorder(gym.make("MergeEnv-v0"))            # or a PettingZoo environment of this package
obs, info = env.reset(seed=3)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
env.save("flights.zip")                            # all recorded flights

save_video("flights.zip", "flight.mp4", flight=0)  # or "flight.gif"
flight = FlightFile("flights.zip")[0]              # reads one flight
flight.image(0).show()                             # one picture (Pillow)
again = fly_again(flight)                          # the same flight, with the same bits on the same computer
```

```
python -m hijax_bluesky.render flights.zip                                  # lists the flights
python -m hijax_bluesky.render flights.zip --flight 0 --out flight.mp4      # writes a video
```

- **Pictures never change a flight.** Observation, reward, end flags and info have the same bits with each render mode
  and with a recorder (tested in the 10 environments).
- **Speed of a video:** 120 simulator updates per second of video, as the window (`speed=`). An MP4 has 30 pictures per
  second and a GIF 25 (`fps=`), so not each update has a picture. `fps=120` gives each one in an MP4. The times in a
  GIF are multiples of 0.01 s, and 50 pictures per second is its maximum.
- **Flight file:** a `.zip` file with JSON. It can come from another person: reading it runs no code, and a damaged file, an
  unknown entry or an entry of more than 200 MB gives a `FlightFileError`. It is drawn without JAX and without a
  screen. The format is at the top of `render/flight.py`. Positions for the pictures are rounded to 1e-6 deg (0.1 m). The
  scenario and the actions have full precision, so `fly_again` is exact.
- Measured on a laptop CPU (`results/p7_measure.json`): a picture takes 0.3 to 1.3 ms. A flight takes 1 to 82 kB in the file (the
  largest: 10 agents, 1,134 s). 200 such flights take 16 MB and 14 s to save; opening the file and reading one flight takes
  0.04 s. Without a render mode and a recorder, a step takes the same time as before (1.6 % less to 1.2 % more).
- `Recorder` keeps its flights in memory until `save`. It records an episode from its `reset` to its end. Put it outside
  the `TimeLimit` wrapper (`Recorder(gym.make(...))`) so that it sees the step limit.
- A flight of a task class of your own can be drawn if its `name` is that of an existing picture, but it cannot be
  flown again from the file.
- `gym.make_vec(..., render_mode="rgb_array")`: `render()` gives a tuple, one picture per episode. A batch has no window; use
  `vectorization_mode="sync"`. `Recorder` takes single environments only. The Stable-Baselines3 batch classes in `extras` have
  no pictures.

The pictures copy BlueSky Gym, also where they are unusual:

- Multi-agent sector_cr: north is to the right and east is up. The circles have half the intrusion distance as radius, so two
  circles touch at the limit.
- vertical_cr, side view: the own aircraft is at its altitude of the update before.
- plan_waypoint and horizontal_cr: a reached waypoint becomes grey in the next decision.
- merge: the ring around the fix has a radius of 10 km, but the rule uses 10 NM. It never becomes grey.
- Single-agent sector_cr: the waypoint is not in the picture.

What is different from the pictures of BlueSky Gym:

- Pillow draws the picture, not pygame. All shapes have the same kind, order, colour, width and position, but pixels at
  the edges of the shapes can differ: at most 0.37 % of the pixels in 28 compared pictures.
- `render()` works in all environments (see above), and after the end of an episode.
- `render()` before `reset()` is a `RuntimeError`. `close()` closes the window only; the environment still works.

Checked against 14 recorded flights of the 10 environments (`scripts/record_render.py`, `tests/test_render.py`; float64, laptop
CPU). A window was looked at on one Linux laptop (`MergeEnv-v0`). Not checked: a window on Windows or macOS,
and pictures on a computer with a GPU.

## Use

One episode (`env.py`). An action is `[N, 2]` in [-1, 1] (column 0 = heading, column 1 = speed).
One step is one decision (10 s). `scenario.agent_mask` tells which aircraft are agents.

- Multi agent: all aircraft are agents.
- Single agent: aircraft 0 is the agent. The other aircraft are intruders. An intruder follows
  its route (`route.py`), ignores its action row and has no counters. The episode ends when
  no agent flies.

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
It is for tests and small experiments, not for speed.

Gymnasium wrapper (`extras/gymnasium_env.py`, extra `wrappers`): `CompetitionEnv` is the same
for the single-agent environment (one agent, 10 intruders on routes).

### Tasks

A task is one environment: a scenario generator in NumPy (`generate`), pure JAX functions
(`reset`, `step`, `active`) and array sizes that are fixed for the task. `tasks/base.py` has the
interface and the batch functions (`batch_reset`, `batch_step`, with auto-reset from a pool of
scenarios). Five wrappers work with each task:

| Wrapper | Type | Task |
|---|---|---|
| `TaskEnv` (`extras/gymnasium_env.py`) | `gymnasium.Env` | single agent |
| `TaskVectorEnv` (`extras/vector_env.py`) | `gymnasium.vector.VectorEnv` | single agent |
| `TaskSB3VecEnv` (`extras/sb3_env.py`) | Stable-Baselines3 `VecEnv` | single agent |
| `TaskParallelEnv` (`extras/zoo.py`) | `pettingzoo.ParallelEnv` | multi agent |
| `TaskZooSB3VecEnv` (`extras/sb3_env.py`) | Stable-Baselines3 `VecEnv`, one row per agent | multi agent |

The BlueSky Gym tasks (2026-12-26). Each one is a frozen dataclass; give it to a wrapper, for
example `TaskEnv(PlanWaypointTask())` or `TaskParallelEnv(SectorCRZooTask(n_agents=10))`:

| Task (module in `tasks/`) | Reference environment | Aircraft rows | One decision | Altitude |
|---|---|---|---|---|
| `PlanWaypointTask` (`plan_waypoint.py`) | `PlanWaypointEnv-v0` | 1 | 10 updates of 1 s | 0 m, phase "ground" |
| `StaticObstacleTask` (`static_obstacle.py`) | `StaticObstacleEnv-v0` | 1 | up to 10 updates of 1 s | 350 m |
| `SectorCRTask` (`sector_cr.py`) | `SectorCREnv-v0` | 32 (5 to 32 real aircraft) | 5 updates of 1 s | 350 m |
| `SectorCRZooTask` (`sector_cr.py`) | `bluesky_zoo/sector_cr` (PettingZoo) | `n_agents` (default 10) | 5 updates of 1 s | 350 m |
| `HorizontalCRTask` (`horizontal_cr.py`) | `HorizontalCREnv-v0` | 6 | 10 updates of 5 s | 0 m, phase "ground" |
| `MergeTask` (`merge.py`) | `MergeEnv-v0` | 20 (ownship + 19 intruders) | 10 updates of 5 s | 10,000 m, phase "cruise" |
| `DescentTask` (`vertical.py`) | `DescentEnv-v0` | 1 | 30 updates of 1 s | 0 to 11,060 m, all phases |
| `VerticalCRTask` (`vertical.py`) | `VerticalCREnv-v0` | 6 (agent + 5 intruders) | 30 updates of 1 s | 0 to 11,060 m, all phases |

Without descent and vertical_cr (see below), checked against 46 recorded BlueSky episodes (`tests/golden/gym_*.npz`: 36 P3 + 10 merge,
46,527 simulator updates in all, laptop CPU, float64; `results/gym_tasks_laptop_cpu_2026-12-27_p4.json`
and the old-36 comparison in `results/p4_measurement_compare.json`):

- Scenario: `task.generate(seed)` gives the scenario of the reference environment after
  `np.random.seed(seed)` (merge: after `random.seed(seed)` and `np.random.seed(seed)`), same bits, 36 of 36 old and 10 of 10 merge (on a CPU without AVX-512, see
  "Tests" above). BlueSky takes one random number of the global NumPy generator at each aircraft
  creation; the generators take it too. The checks below start from the recorded scenario.
- Flight in plain JAX (no `jit`): position, heading, speeds, targets and performance values of
  each update have the same bits as BlueSky in all updates of the old 36 episodes. This is not true
  for each episode: the sine and the cosine of JAX on a CPU differ from those of NumPy by 1 ulp
  (unit in the last place) in about 0.15 % of the arguments (measured on 1,000,000 values). The
  position update rounds most of these differences away. An independent check on DAIC found it in
  2 of 248 new episodes (horizontal_cr seed 33): the longitude of one aircraft differs by 1 ulp
  (8.9e-16 deg) from update 265 on.
- With `jit`: all end flags and all integer values are equal. Largest float differences of the
  old 36 episodes (merge: see below): position 7.8e-14 deg, heading 3.6e-12 deg, TAS 6.2e-12 m/s, distance flown 7.9e-10 m,
  observation 1.1e-11, reward 3.4e-14. The observation value is the track of an intruder with a
  relative speed of 0.27 m/s. The track is the angle of the relative velocity, so its round-off
  grows as 1 / relative speed; the reference formula has the same property. The tests check
  the track difference times the relative speed (largest 7.0e-12 m/s). Without the track
  values the largest observation difference is 1.0e-12.
  The drift to a waypoint (heading minus bearing) has the same property near the waypoint: the
  round-off of the bearing grows as 1 / distance. The tests check the difference of the drift
  values, and of the reward values that take the drift, times the distance to the waypoint
  (largest 1.1e-8 m for the observation). The decisions, the rules for the limits and the
  results of the independent checks are in `docs/DECISIONS.md`.
- The observation in plain JAX is not bit-identical (largest difference 3.5e-15, in merge 4.4e-14
  for the track of an intruder): BlueSky computes its bearings with a compiled function. The
  reward in plain JAX has the same bits in the five single-agent tasks; in the multi-agent sector_cr it differs by 4.4e-16 at most.

Merge has its own rules and known differences:

- With `jit`, largest differences of the 10 merge episodes: position 3.6e-11 deg, heading 1.9e-8 deg,
  TAS 3.7e-13 m/s, distance flown 1.2e-10 m, observation 5.7e-13, reward 2.2e-16. The heading value
  comes from one intruder near its waypoint: the round-off of the bearing grows as 1 / distance. The
  heading error times the distance to the waypoint is at most 1.5e-7 m.
- The fix, runway and intrusion tests use strict NM thresholds: 10, 20 and 4 NM. They do not use
  the km value of `obs.drift`.
- Intruders use wrapped FIX/RWY route waypoints; the ownship observation uses the raw values. LNAV
  ends at the route end and the aircraft flies on. VNAV stays off.
- The static CR phase requires a Python scalar altitude. Array altitudes raise `ValueError`;
  tasks with a changing altitude use `kinematics.substep_vertical`.
- Plain JAX has measured last-bit differences in `hdg`, `ap_trk`, `tgt_hdg`, `curlegdir`, `lat`,
  `lon`, `turndist` and the post-route position check; the tests use R2 limits. The user
  approved these exceptions and the limits (D23, D29 in `docs/DECISIONS.md`). The two route checks use
  a frozen waypoint distance and the distance flown after route end.
- `faf_reached` is float64 in the declared port space. BlueSky gives int64; the record metadata
  keeps that dtype difference.
- Two resets with no update between them are excluded (C1), wherever they occur. BlueSky keeps the
  queued route commands of the first reset, so an intruder can have a third waypoint in the
  second episode; the port starts a fresh two-waypoint route. Examples: the first episode of
  `main.py` with `TRAIN = False`; the first training episode of `main.py` with `TRAIN = True`
  (`env.reset()` comes before `model.learn()`, which resets again); an SB3 evaluation after an
  automatic reset.
- The first zero-40 scratch check covered 300 updates and reported six plain-JAX failures. The
  extended check covers all recorded updates and reports nine zero-seed plain-flight failures over
  500 updates (seeds 12, 16, 18, 20, 23, 26, 30, 34 and 35), including `lat`, `lon` and `turndist`.
  All 40 zero JIT flight and decision checks pass. The random-40 measurement also has 21 episodes
  over the old limits; see `results/p4_extended40_limits.json`. The proposed limits are
  applied (D28) and approved (D29); all 90 raw episodes pass against them
  (`results/p4_extended40_approved.json`). The first check is retained in
  `results/p4_zero40_limits.json`.

Descent and vertical_cr climb and descend (`kinematics.substep_vertical`), so each aircraft has its own
altitude and flight phase. Checked against 104 BlueSky episodes: the 24 in `tests/golden/` and 80 more
(seeds 100 to 119, policies `random` and `land`), 185,580 updates, laptop CPU, float64
(`results/p5b_measure104.json`):

- Scenario: the same bits in all 104 episodes, and in 4,060 more resets of BlueSky (1,000 descent,
  3,060 vertical_cr). The random stream is then at the same place.
- With `jit`: the flight phase, the speed limits, the capture of an altitude, the altitude itself, the
  reward, the end flags, the intrusions and `final_altitude` are equal at each update or decision.
  Largest float differences: position 2.3e-14 deg, vertical speed 4.3e-14 m/s, TAS 1.6e-12 m/s,
  distance flown 4.1e-10 m, observation 1.4e-14 (2.8e-14 on 136 episodes, `results/p5b_scan_decisions.json`).
- Plain JAX, flight: the same bits, with one exception. In 9 of the 52 vertical_cr episodes the longitude of
  one intruder differs, by 1.7e-15 deg at most. The cause is one sine or cosine that differs by 1 ulp
  (see above). The test has a limit of 2e-14 deg for it (D49 in `docs/DECISIONS.md`).
  Above 11,000 m the exponential can also differ by 1 ulp (at 0.5 % of the altitudes; in none of these episodes).
- Plain JAX, decisions (136 episodes, on the recorded flight): the reward, the end flags and the descent
  observation have the same bits. In vertical_cr a few values of the intruders (`x_r`, `y_r`, `vx_r`, `cos_track`,
  `sin_track`, `intruder_distance`) differ, by 4.4e-16 at most (`results/p5b_plain_decisions.json`). `vy_r` differs
  by 1e-31 at most, only when an intruder flies at heading -90.00000000000001 deg (D58).
  A whole `step` of these two tasks without `jit` has round-off, because JAX compiles its `lax.scan` (D57):
  TAS 1.3e-12 m/s, observation 2.8e-14 (largest measured, `results/p5_small_numbers.txt`).
  The reward, the end flags and the altitude stay equal.
- GPU (NVIDIA A40, job 352992): 576 passed, 5 skipped, 0 failed. CPU with AVX-512 (job 353496, commit 2a9fea8, with
  `lax.scan`): 600 passed, 5 skipped, 0 failed, and the 24 slow tests passed. Its measured values are exactly those of
  job 348045, before `lax.scan`.
- `DescentTask` starts each episode with a new aircraft. The reference does not remove the aircraft of
  an episode that stopped before its end, so there the next episode starts with the old aircraft.
- An action outside -1 to 1 is not clipped, as in the reference: an action of 2 asks for 25 m/s.
- In vertical_cr the agent flies TO the runway point, and the runway distance is 200 km minus the
  distance to that point. So the episode ends about 200 km after the point, as in the reference.
- `final_altitude` is a float here. The reference gives the integer 0 before the end and -100 after a crash.

Known difference for very small headings, in each environment that sends the heading command: BlueSky
receives the target heading as text. Python writes a value other than 0 between -1e-4 and 1e-4 deg
with an exponent (`5e-05`), and BlueSky does not accept this text: it rejects the command and keeps the
old target heading. The port turns to the new target. Measured in `MergeEnv-v0` (for a target of 5e-05 deg
BlueSky keeps the old target; for 0.0002 deg both agree). It is very rare: about 6 in 10 million
decisions, if the headings are uniform (an estimate). The port does not copy it (D38 in `docs/DECISIONS.md`).

The tasks copy the reference, also where it is unusual (text at the top of each module):
plan_waypoint and horizontal_cr fly at 0 m, where BlueSky limits the speed to 89 m/s;
static_obstacle gives the reward of the last update of a decision only; the multi-agent
sector_cr has no time limit. They have the step limit of the registered environment (Gymnasium
`TimeLimit`) as `max_steps`. Different to the reference: `average_drift` is a sum divided by a
count; plan_waypoint starts each episode with a new aircraft; the single-agent sector_cr has
at most `max_aircraft` (32) aircraft and raises an error for a scenario with more.

The competition classes (`CompetitionEnv`, `CompetitionZooEnv`, `CompetitionVectorEnv`,
`CompetitionSB3VecEnv`, `CompetitionZooSB3VecEnv`) are these wrappers with the competition task
(`tasks/competition.py`) and the argument names of the reference environments. Wrappers with
equal tasks use the same compiled functions. Limits of this version:

- `tests/toy_task.py` is a small task for the tests of the wrappers; it is not an environment of
  BlueSky Gym.
- An observation is a dict of arrays. A task with `flat_obs = True` (sector_cr multi agent) gives
  one flat array per agent.
- The flight model of all tasks but descent and vertical_cr is level flight. The competition task flies between 75 ft and 10,000 ft
  (limits not included); another `altitude` is an error there. `kinematics.substep(ground=True)`
  is the flight phase "ground" of OpenAP (an altitude of 75 ft or less; plan_waypoint and
  horizontal_cr fly at 0 m). The aircraft state holds the altitude, the vertical speed and their
  selected values, but an update does not change them.
- The simulated time of one simulator update is a parameter (`EnvParams.dt`, `dt` of a task). The
  golden data check 1 s, and 5 s for horizontal_cr.
- Array sizes of the competition task: 16 sector vertices, 16 vertices per area, 4 route
  waypoints. A scenario that needs more gets larger arrays and JAX compiles one more time. In
  2000 generated scenarios per mode, 0.75 % (mode "competition") and 0.85 % (mode "paper")
  had more than 16 sector vertices (largest: 25).

Gymnasium vector environment (`extras/vector_env.py`, extra `wrappers`): `CompetitionVectorEnv`
has the calls of `gymnasium.vector.VectorEnv` for the single-agent task. In the backend it
flies all episodes as one batch, with one compiled call per step.

```python
from hijax_bluesky.extras.vector_env import CompetitionVectorEnv

venv = CompetitionVectorEnv(num_envs=1024)             # a pool of 256 generated scenarios
obs, info = venv.reset(seed=0)                         # obs: {key: [1024, slots]} NumPy arrays
obs, reward, terminated, truncated, info = venv.step(actions)   # actions: [1024, 2]
```

- Use it when the policy is not in JAX (PyTorch, a standard RL library). Such a policy cannot
  run inside the compiled JAX program, so this class is the practical path. When the policy
  is in JAX, use `batch_env` in one compiled loop (see "Training on a GPU"): it is faster, and
  the flights are the same.
- Each episode gives the values of the single wrapper `CompetitionEnv`: observation keys,
  reward, end flags and info keys. Test (`tests/test_vector_env.py`, 6 episodes, 24 decisions,
  18 resets): end flags, counters, drawn scenarios, reward and total reward are equal;
  the observation differs by at most 3.4e-15 (laptop CPU, float64).
- Auto-reset is in the same step (`AutoresetMode.SAME_STEP`). When an episode ends, `obs` is
  the first observation of the new episode. `info["final_obs"]` and `info["final_info"]` hold
  the last values of the old episode.
- A reset draws a scenario of the pool. It does not make a new scenario.
- Each `step` returns to Python and copies its results to NumPy. Not measured yet: the speed
  of this class, on a CPU and on a GPU.
- Not done: a Gymnasium vector class for the multi-agent task (PettingZoo has no standard for
  it). For Stable-Baselines3 see below.

Stable-Baselines3 (`extras/sb3_env.py`, extra `sb3`). BlueSky Gym trains with Stable-Baselines3
(SB3), and SB3 has its own vector type (`VecEnv`). Two classes have that type and fly the
batch in the backend:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from hijax_bluesky.extras.sb3_env import CompetitionSB3VecEnv, CompetitionZooSB3VecEnv

# Single agent: one SB3 environment = one episode. Dict observation.
venv = VecMonitor(CompetitionSB3VecEnv(num_envs=256))
model = PPO("MultiInputPolicy", venv).learn(1_000_000)

# Multi agent, one shared policy: one SB3 environment = one agent of one episode.
venv = VecMonitor(CompetitionZooSB3VecEnv(n_episodes=64, n_agents=10))   # 640 rows, flat observation
model = PPO("MlpPolicy", venv).learn(1_000_000)
```

- `CompetitionZooSB3VecEnv` gives the view of `train_zoo.py` of the reference repo (one shared
  policy; SuperSuit `black_death_v3` and `pettingzoo_env_to_vec_env_v1`), for many episodes at
  once. An agent that ends gets `done` and `info["terminal_observation"]`. Then its row is
  zeros (observation 0, reward 0) until the last agent of its episode ends. Then each row of
  the episode gets the first observation of a new episode.
- `flatten=True` gives one vector per agent with the keys in sorted order, as
  `gymnasium.spaces.flatten` and as `FlattenObs` of `train_zoo.py`. It is the default for the
  multi-agent class. `flatten=False` gives a dict (default for the single-agent class).
- Tests (`tests/test_sb3_env.py`, laptop CPU, float64). Single agent: the same values as
  `CompetitionVectorEnv`. Multi agent against a loop of single `CompetitionZooEnv` wrappers
  (6 episodes, 24 decisions, 18 resets, 40 goal captures): end flags, counters, drawn
  scenarios, reward and total reward are equal; the observation differs by at most 3.3e-16.
  A short `PPO` run works on each class.
- Not checked: a comparison with SuperSuit itself (it is not a dependency). The zero-row rule
  was written from the description in the reference repo.
- Not measured: the speed, and the result of a training.
- The `info` of a step is empty, except in the step in which the agent ends.

## Training on a GPU

`extras/batch_env.py` is the batched environment with the observation and the default reward
of the competition environments. `reset` and `step` are pure JAX. With a policy in JAX, the
full loop (policy, flight, observation, reward, auto-reset) runs in one compiled function on
the GPU. No data goes to the CPU per step.

```python
from functools import partial
import jax
import numpy as np
from jax import lax
from hijax_bluesky.extras import batch_env
from hijax_bluesky.scenario_gen import make_generator    # needs the extra `scenario`

jax.config.update("jax_enable_x64", True)   # the flights of BlueSky; before the first JAX call

# `policy` and `policy_params` are yours. An example with no parameters:
#   policy = lambda params, obs, k: jax.random.uniform(k, (4096, 10, 2), minval=-1.0, maxval=1.0)
#   policy_params = None

# Once, on the CPU (NumPy and shapely): a pool of scenarios.
gen = make_generator("competition", n_obstacles=5, n_intruders=0, n_agents=10)
rng = np.random.default_rng(0)
pool = batch_env.make_pool([gen.generate(rng) for _ in range(1024)])
pool = jax.tree.map(jax.numpy.asarray, pool)      # to the device, once

step = partial(batch_env.step, kind="ma")         # "sa": one agent, intruders on routes

@jax.jit
def rollout(policy_params, bstate, obs, key):
    def body(carry, k):
        bstate, obs = carry
        action = policy(policy_params, obs, k)    # your policy: [B, N, 2] in [-1, 1]
        bstate, tr = step(bstate, pool, action)
        return (bstate, tr.obs), (obs, action, tr.reward, tr.done)
    return lax.scan(body, (bstate, obs), jax.random.split(key, 128))

bstate, obs = batch_env.reset(jax.random.split(jax.random.key(0), 4096), pool)
(bstate, obs), trajectory = rollout(policy_params, bstate, obs, jax.random.key(1))
```

- `obs` is a dict `{key: [B, N, slots]}` with the 19 keys of the reference. Row `n` is the
  observation of aircraft `n`.
- `tr.obs` is the observation for the next action. Where `tr.done.episode` is True, it is the
  first observation of a new episode. `tr.final_obs` and `tr.final` hold the last observation
  and the last state of the old episode (the total counters are in `tr.final.metrics`).
- The reward and the end flags of an aircraft are valid only if it was an alive agent at the
  start of the decision. Mask the loss with `bstate.state.alive` (taken before the step) and
  the `agent_mask` of the pool. The observation row of another aircraft has no meaning.
- The episodes of a reset come from the pool. Make the pool large enough for your training, or
  make a new pool on the CPU from time to time.
- Values that you do not use (for example `tr.final_obs`) cost nothing inside a `jit` function:
  the compiler removes them.
- For the flights of BlueSky use float64 (`jax.config.update("jax_enable_x64", True)`). float32
  is faster on a GPU, but the flights drift (see "Number type").
- For a custom observation or reward, copy `batch_env._step_one` and replace `observe` or
  `base_reward`. The core (`batch.step`) gives the state and the raw events.

Test (`tests/test_batch_env.py`): the batch against a loop of single wrappers, 6 episodes,
24 decisions, 18 resets, multi agent and single agent. Agents, end flags, counters, drawn
scenarios and reward: equal. Observation: not the same bits; largest difference 3.4e-15
(laptop CPU, float64; test limit 5e-14).

Speed with the observation and the reward (laptop CPU, float64, batch 64, 50 decisions, one
short run, 2026-12-03), in decisions per second:

| Environment | Flight only (`batch.step`) | With observation and reward (`batch_env.step`) |
|---|---|---|
| Multi agent, 10 aircraft | 14,800 | 6,200 |
| Multi agent, 20 aircraft | 8,900 | 4,600 |
| Single agent, 10 intruders | 6,600 | 4,200 |

- An aircraft that reaches its goal gets the observation of the capture second (as the
  reference). The multi-agent decision keeps the traffic of each of its 10 seconds and computes
  one observation at the end, with the right second for each aircraft. A first version computed
  the observation at each second: 1,700 and 900 decisions per second. It stays as
  `decisions.decision_ma_each_second`. The two versions give the same state, flags and reward;
  the observation differs by round-off (largest 7.7e-15, 538 decisions, 40 captures).

On a GPU (DAIC job 233799, 2026-12-03, NVIDIA RTX PRO 6000 Blackwell Server Edition), best rate
over the batch sizes 1 to 65536, compiled loop, in million decisions per second:

| Environment | Flight only, float64 / float32 | With observation and reward, float64 / float32 |
|---|---|---|
| Multi agent, 10 aircraft | 2.44 / 24.0 | 1.40 / 9.38 |
| Multi agent, 20 aircraft | 1.05 / 13.7 | 0.54 / 4.27 |
| Single agent, 10 intruders | 1.70 / 18.8 | 1.10 / 8.34 |

- With the observation and the reward the rate is 51 to 65 % of the flight-only rate in float64,
  and 31 to 44 % in float32.
- The best batch size was 16384 or 65536.
- This GPU is not the A40 of the table in "Speed". Do not compare the two tables as one machine.
- The reference environment (`env.step` of BlueSky with its observation and reward, one process
  on the laptop) gives 33.9 / 15.3 / 93.0 decisions per second. The float64 rate above is about
  41,000 / 35,000 / 12,000 times that. This is a batch on a GPU against one episode on a laptop,
  not a like-for-like test of one flight.
- The test suite passes on this GPU: 216 passed (float64, limit 1e-6 in place of equal bits).
- Machine check of this job (`scripts/fingerprint.py`, 21 recorded episodes, float64), laptop
  CPU against this GPU: counters and end flags equal, 21 of 21; state bits not equal; largest
  difference 8.0e-10 deg (heading), 2.3e-8 m (distance flown). These are the numbers of the A40.
  Laptop CPU against the CPU of the node: the same bits, 21 of 21.
- Job 233798 ran the same tests on an NVIDIA A40: 216 passed. The A40 and the RTX PRO 6000
  give the same state bits at each decision, 21 of 21 episodes
  (`fingerprint.py --compare`, the GPU files of the two jobs; output in
  `results/fingerprint_compare_gpu_233798_233799.txt`).
- Command: `scripts/benchmark.py --env obs --name <name>`. Job file: `scripts/daic_gpu.sbatch`.
- Results: `results/benchmark_daic_gpu_233799.json`, `results/benchmark_daic_gpu_obs_233799.json`,
  `results/gpu_tests_233799.txt`, `results/fingerprint_compare_233799.txt`.

## Differences to BlueSky Gym

| Point | BlueSky Gym competition environments | hijax-bluesky |
|---|---|---|
| Simulator | BlueSky (Python, NumPy, text commands) | Pure functions in JAX (`jit`, `vmap`) |
| Episodes at once | One per process | Any number (`batch.py`), with auto-reset |
| Interface | Gymnasium (single agent), PettingZoo (multi agent) | Core: `step(state, scenario, action) -> state, events, done`. The two wrappers in `extras` have the interface of the reference environments |
| Reward | In the environment | Not in the core. The core gives raw events. `extras/base_reward.py` is the reference reward |
| Observation | In the environment | Not in the core. `extras/observations.py` is the reference observation |
| Aircraft that reach the goal (multi agent) | Deleted from the traffic | Fixed number of aircraft and an alive mask |
| Scenario | Made at each reset | Made in NumPy before the flight. A reset inside `jit` draws one scenario of a pool |
| Performance model | OpenAP in BlueSky | A copy of the OpenAP formulas that act in this task. A320 only, one constant altitude, no wind |
| Number type | float64 | float64 or float32 (from the scenario arrays). Only float64 gives the flights of BlueSky |
| Pictures | pygame | The same shapes, drawn with Pillow (optional extras). Also flight files, MP4 and GIF |
| Other BlueSky Gym environments | Yes | Yes, with the same ids (`hijax_bluesky.gym`, `hijax_bluesky.zoo`) |

Not ported: text commands, plugins, conflict detection, altitude changes, wind, turbulence,
other aircraft types.

### Largest measured difference to BlueSky

float64, `jit`, CPU. Each value is the largest difference found against the BlueSky records
(21 episodes of up to 3000 s, 12 multi agent and 9 single agent).

| Value | Largest difference | In plain terms |
|---|---|---|
| Score counters, end flags, alive mask, time, active waypoint | 0 | Equal at each second, in all 21 episodes |
| Position of an agent | 3.6e-13 deg | About 0.04 micrometre |
| Position of an intruder on a route (single agent) | 4.8e-11 deg | About 5 micrometres |
| Heading of an agent | 1.4e-11 deg | |
| Heading of an intruder on a route | 1.0e-9 deg | |
| True airspeed | 9.8e-12 m/s | |
| Distance flown | 1.0e-8 m | After 3000 s of flight |
| Reward of one decision / of an episode | 7.5e-15 / 4.6e-13 | |
| Observation value, multi agent / single agent | 4.7e-12 / 1.7e-11 | Values are normalised (order 1) |

- The largest difference of all is 1.0e-9 deg, in the heading of an intruder that flies a route.
- With a policy in the loop (single agent, trained policy with its heading mask, seed 42, same
  machine): 50 of 50 flights have the same 8 score metrics as BlueSky. See `hijax-cross-test`.
- Fly straight, 1000 episodes of seed 42: mean and standard deviation of the 8 score metrics are
  equal to BlueSky, for single agent and multi agent (largest difference 1.1e-16).
- On a GPU (NVIDIA A40) the state differs from the CPU result by at most 8.0e-10 deg (heading)
  and 2.3e-8 m (distance flown). Counters and flags are equal (21 of 21 episodes).
- float32 is much larger: positions drift by about 210 m to 2.5 km. See "Number type".
- Not tested: multi agent with a trained policy, other aircraft types, other altitudes.

Known differences in the results:

- An agent that captures its goal in the second of the time limit (single agent): the reference
  gives `terminated` and `truncated`. `env.end_decision` gives only `terminated`. The Gymnasium
  wrapper gives both flags, as the reference.
- The observation sorts the intruders and the areas by distance. For two equal distances the
  port puts the lower index first. The reference uses NumPy `argsort`, which has no fixed order.
- `static_np` raises an error when a scenario has more areas than observation slots. The
  reference drops the farthest areas.
- With `jit` the state differs from BlueSky by round-off (see "Fidelity to BlueSky").

A fact of BlueSky that the port copies: after `bs.init`, BlueSky uses its compiled (C++)
distance functions. Their formulas and last bits differ from the Python functions of BlueSky.
The route autopilot and the reference observation use the compiled functions
(`geo.qdrdist`, `geo.kwikqdrdist_compiled`). The score metrics use a Python copy (`geo.kwikqdrdist`).

## Speed

How much faster than BlueSky, in short (flight only, float64, same task):

| Environment | BlueSky `bs.sim.step` | JAX, laptop CPU | JAX, GPU (NVIDIA A40, large batch) |
|---|---|---|---|
| Multi agent, 10 aircraft | 130.5 decisions/s | 115 times faster | about 6,100 times faster |
| Multi agent, 20 aircraft | 124.7 decisions/s | 72 times faster | about 2,800 times faster |
| Single agent, 10 intruders | 126.1 decisions/s | 55 times faster | about 4,600 times faster |

- The BlueSky rate is that of one episode in one process on the laptop. The GPU rate is the
  sum over a batch of 65536 episodes on another machine. So the GPU column shows what a
  training run can get, not a like-for-like test of one flight.
- These rates are for the flight only. A training loop is as fast as its slowest part. With an
  observation, a policy or a shield in Python, that part sets the pace. Measured with a trained
  policy and its heading mask in Python: 1000 episodes took 1662 s with JAX (6 processes, laptop)
  and 8122 s with BlueSky (1 process, DAIC node).

Details follow.

Measured on 2026-12-02 on one laptop (Intel i7-8750H, CPU only, one process), jax 0.12.1.
Unit: decisions per second. One decision is 10 simulated seconds. Random actions.

| Environment | BlueSky `env.step` | BlueSky `bs.sim.step` only | JAX core, float64 | JAX core, float32 |
|---|---|---|---|---|
| Multi agent, 10 aircraft | 33.9 | 130.5 | 15,000 | 25,000 |
| Multi agent, 20 aircraft | 15.3 | 124.7 | 9,000 | 13,000 |
| Single agent, 10 intruders | 93.0 | 126.1 | 7,000 | 12,000 |

- JAX core: `batch.step` in one compiled loop, batch 16 to 1024 (rounded). No observation, no reward.
- `bs.sim.step` only: the flight of BlueSky with no metrics, no observation and no reward. This is
  the like-for-like comparison: the JAX core is 55 to 115 times faster in float64.
- `env.step`: the reference environment with its metrics, observation and reward. The JAX
  numbers do not include an observation, so this comparison is not like for like.
- On this CPU the rate does not grow with the batch size (batch 1: 14,000 for 10 aircraft).
- One compiled call per decision from Python: 3,500 at batch 1, 15,400 at batch 256 (10 aircraft, float64).
- The first call compiles: 1 to 6 s.
- Plain JAX without `jit` is slow (20 to 70 s per episode). Always use `jit`.
- Not measured: the two wrappers.

On a GPU (DAIC cluster, NVIDIA A40, jobs 230171 and 231141, 2026-12-02 and 2026-12-03),
best rate over the batch sizes 1 to 65536, in million decisions per second:

| Environment | float64 | float32 | Against the laptop CPU, float64 / float32 |
|---|---|---|---|
| Multi agent, 10 aircraft | 0.79 | 6.1 | 51 / 237 times |
| Multi agent, 20 aircraft | 0.35 | 3.3 | 38 / 248 times |
| Single agent, 10 intruders | 0.58 | 4.0 | 81 / 325 times |

- The GPU needs a large batch. At batch 1 it is slower than the laptop CPU (1,800 against 14,000).
  float64 levels off near batch 4096.
- float32 is about 7 times faster than float64 on this GPU, but it does not give the flights of BlueSky.
- The two jobs agree within 0.2 %.

Same result on another machine (`scripts/fingerprint.py`, 21 recorded episodes, float64):

| Laptop CPU (Intel) against | Counters and flags | State bits |
|---|---|---|
| DAIC CPU (AMD EPYC) | equal, 21 of 21 | equal, 21 of 21 |
| DAIC GPU (NVIDIA A40) | equal, 21 of 21 | not equal; largest difference 8.0e-10 deg |

The tests pass on the three machines (212 tests at that time; 216 on 2026-12-03 on the laptop
CPU and on a GPU of job 233799). On a GPU the tests accept a difference below
1e-6 in place of equal bits (`tests/backend.py`).

Scripts: `scripts/benchmark.py` (JAX), `scripts/benchmark_bluesky.py` (needs BlueSky).
Results: `results/benchmark_laptop_cpu.json`, `results/benchmark_bluesky_laptop_cpu.json`.
GPU: `results/benchmark_daic_gpu_231141.json`, `results/fingerprint_*.json`, job file `scripts/daic_gpu.sbatch`.

## Number type: float64 or float32

The code takes its number type from the scenario arrays (`scenario_np.to_arrays(..., dtype=np.float32)`).
For float64, enable it before the first JAX call: `jax.config.update("jax_enable_x64", True)`.

**The two number types give different results.** Do not expect the flights or the score of BlueSky in float32.

21 recorded BlueSky episodes of the competition task (up to 3000 s), `jit`, laptop CPU:

| Largest difference to BlueSky | float64 | float32 |
|---|---|---|
| Position, multi agent | 3.6e-13 deg (about 0.04 micrometre) | 0.0019 deg (about 210 m) |
| Position, single agent: the agent | 5.7e-14 deg | 0.0015 deg |
| Position, single agent: intruders on a route | 4.8e-11 deg (about 5 micrometres) | 0.034 deg (about 2.5 km) |
| Heading, multi agent | 1.4e-11 deg | 0.014 deg |
| Heading, single agent: the agent | 1.1e-12 deg | 0.0055 deg |
| Heading, single agent: intruders on a route | 1.0e-9 deg | 1.7 deg |
| True airspeed, multi agent | 9.8e-12 m/s | 0.051 m/s |
| Distance flown, multi agent | 1.0e-8 m | 180 m |
| Multi-agent episodes with different counters | 0 of 12 | 8 of 12 |
| Single-agent episodes with different counters | 0 of 9 | 1 of 9 |

- float64 gives the flights of BlueSky, with round-off only. Use it to compare with BlueSky and for each
  reported result.
- float32 is faster, but it is not a fidelity mode. The rounding errors add up during the flight. In 3 multi-agent
  episodes, the goal capture of one aircraft also differs. In 1 single-agent episode, the end differs. All values
  stay float32 (`tests/test_float32.py`).
- State the number type with each result that you publish.
- Not measured: the score of a policy trained in float32 and tested in float64.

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

Reference: the competition environments of the official BlueSky Gym repo
(https://github.com/TUDelft-CNS-ATM/bluesky-gym), branch `AI4REAL-NET-Competition`, commit
0093001 of 2026-07-24 (checked on 2026-12-02). The work used the team copy
(`ttpioger/bluesky-transformer`, branch `clean`, commit eea6d71). The folders `bluesky_gym/`,
`bluesky_zoo/` and `core/` of the two are equal (`git diff`, 0 files). The branch `main` of the
official repo does not have the competition environments.
Libraries: bluesky-simulator 1.1.1, openap 2.5.0.

| Test | Result (2026-12-02, CPU, float64) |
|---|---|
| Distance, bearing, speed conversions, A320 speed limits | Same bits as BlueSky in plain JAX. With `jit`: round-off, at most 2.9e-12 m/s and 5.7e-14 NM. |
| Point in polygon | 72,000 points in 36 polygons, 0 differences. This includes points on vertices and edges. |
| Scenario generator, mode "competition" | Bit-identical to 7 recorded BlueSky scenarios. |
| One second of flight, 77 aircraft, 120 s | Same bits as BlueSky in plain JAX. With `jit`: round-off (true airspeed 1.5e-12 m/s, heading 1.3e-13 deg). |
| 12 multi-agent episodes (up to 3000 s) | Counters, alive mask, end flags and time are equal. With `jit` the state differs by round-off: at most 3.6e-13 deg in position, 1.4e-11 deg in heading, 9.8e-12 m/s in speed. |
| 9 single-agent episodes with 10 intruders on routes (up to 3000 s) | Counters, end flags, time, route flag and active waypoint are equal at each second (30 routes, 17 waypoint switches). Plain JAX: the agent has the same bits as BlueSky; intruders differ by at most 6.6e-11 deg in heading. With `jit`: agent 1.1e-12 deg in heading, 5.7e-14 deg in position; intruders 1.0e-9 deg in heading, 4.8e-11 deg in position. |
| `vmap` against a loop; batch with auto-reset against a loop | Same bits. |
| More padding (aircraft, areas, vertices) | Same bits for the real aircraft. |
| A finished aircraft or a padding aircraft | No effect on the other aircraft (same bits). |
| PettingZoo wrapper | It passes the PettingZoo API check. Three recorded BlueSky episodes replayed through the wrapper: equal end flags and counters; reward within 1e-13. |
| Gymnasium wrapper (single agent) | It passes the Gymnasium API check. Three recorded BlueSky episodes replayed through the wrapper: equal end flags and counters; reward within 1e-13. |
| Observations of the Gymnasium wrapper, 9 episodes, 309 records | Values agree to round-off: at most 1.7e-11 (relative track of an intruder), 1.6e-11 (relative speed), 4.1e-12 (relative position); the agent's own values below 6e-13. The intruder values differ more than in the multi-agent case, because an intruder on a route differs more from BlueSky. |
| Observations of the PettingZoo wrapper, 12 episodes | Same agents as BlueSky in each record. Values agree to round-off: at most 4.7e-12 (bearing to a sector point); distances and positions below 2e-13. |
| Observation in plain JAX on recorded BlueSky states (no simulator round-off), 21 episodes | Multi agent: 838,202 values, 902 with other bits (0.11 %), largest difference 1.1e-15. Single agent: 40,479 values, 48 with other bits (0.12 %), largest 7.8e-16. `airspeed`, `obstacle_radius`, `inside_sector`: same bits. Not bit-identical. |
| Cross-simulator test, fly straight, 1000 episodes of seed 42 (competition protocol) | Single agent (1000 flights) and multi agent with 10 agents (10,000 flights): the mean and the standard deviation over the flights of the 8 score metrics are equal to the BlueSky result (largest difference 1.1e-16). The BlueSky file has no value per flight. |
| float32 | All values stay float32. Not equal to BlueSky: see "Number type". |

Limits of the route test: the 9 episodes use 3 scenarios. All routes have 1 or 2 waypoints
after the spawn point, as the generator makes them. The turn distance of a waypoint is not in
the record; the test sees it only through the second of each switch.

A GPU: see "Speed" (tests and machine check). A trained policy (single agent, seed 42): see
"Differences to BlueSky Gym". Not tested yet: a comparison of each flight (not only
statistics) on 1000 episodes on one machine; multi agent with a trained policy. The wrappers were tested with
gymnasium 1.4.0 and pettingzoo 1.28.0; the reference environment uses 1.2.3 and 1.26.1.

## Golden data

`scripts/record_golden.py`, `scripts/record_golden_gym.py`, `scripts/record_vertical.py`, `scripts/record_api.py` and
`scripts/record_render.py` record the
data in `tests/golden/` from BlueSky. They need the reference repo and its environment. The ten merge files are 4,404,740
bytes (4.40474 MB), the 25 files of descent and vertical_cr 5,880,182 bytes; the golden directory has 144 `.npz` files and 45,987,788 bytes. See the text at the top
of each script.

## License

Copyright (c) 2026 The hijax-bluesky authors.

This project is free software under the GNU Lesser General Public License, version 3 only
(`LGPL-3.0-only`). The file `LICENSE` has the text of this license. The file `COPYING` has the
text of the GNU General Public License, version 3, to which the first license refers.
The project comes with no warranty.

You can import this project in code that has another license. If you change this project and
give it to other persons, the changed project stays under the GNU LGPL v3.

Parts of this project come from other projects:

- **BlueSky Gym** (MIT License, Copyright (c) 2025 TU Delft). Part 1 of
  `src/hijax_bluesky/scenario_gen.py` is a copy of `core/scenario.py`. The projections, the drawing functions and the
  pictures in `src/hijax_bluesky/render/scene.py` follow `core/rendering.py` and the environments. The default
  observation, the default reward and the wrappers follow its competition environments.
- **BlueSky** 1.1.1 (MIT License, Copyright (c) 2025 TU Delft). The simulator is a port of its
  kinematics, autopilot, route and performance code. The data in `tests/golden/` were recorded
  from it.
- **OpenAP** 2.5.0 (GNU LGPL v3). BlueSky uses it for drag and fuel flow.
  `src/hijax_bluesky/perf.py` has these formulas in JAX, and `constants.py` has the A320 values
  that OpenAP gives. OpenAP is not a dependency of this project. This is the reason for the
  GNU LGPL v3.

The file `LICENSE.MIT` keeps the MIT License text and the copyright notice of TU Delft for the
parts from BlueSky Gym and BlueSky.
