# Decision log of hijax-bluesky

This file records what was decided, who decided it, and on which evidence. It also records the
recommendations of the independent checks ("judges") and what was done with each one. A final
check of the whole project starts from this file.

How to use it:

- Add one row per decision, with the date, who decided, and the evidence (file, job, number).
- "User, in words" means the user wrote the decision. "User, by commit" means the user committed
  the change but did not state the decision in words. "Claude, proposal" means it is not confirmed.
- Never delete a row. A decision that is replaced gets the note "replaced by D<n>".
- A number in this file comes from a result file in `results/`, or from a judge report (then the
  commit and the Slurm job are named). ulp = unit in the last place of a float64 value.

## 1. What the project must do (the claims a final check must test)

| # | Claim | State on 2026-12-27 |
|---|---|---|
| G1 | A user of BlueSky Gym changes one import line and keeps the same calls: `register_envs()`, environment ids, observation keys, spaces, reward, end flags, info keys, `render_mode`. | Not reached. Same ids are step P6, rendering is step P7. Today the user builds a wrapper from a task class. |
| G2 | For the same seed, each environment gives the same scenario as BlueSky Gym. | Same bits on CPUs without AVX-512; 1 ulp in 3 of 36 scenarios on a CPU with AVX-512 (D14). |
| G3 | The flight, the observation, the reward and the end flags are those of BlueSky Gym, to round-off in float64. | Checked for 5 environments of the plan (36 recorded episodes) and for the competition environment. merge, descent and vertical_cr are not ported. |
| G4 | A model trained in BlueSky Gym works without change. | Not tested. The observation check makes it likely. |
| G5 | The port is faster than BlueSky Gym, so research goes faster. | Not measured for the new tasks (step P8). |
| G6 | Not in scope: `bs.traf`, stack commands, scenario files, plugins, the BlueSky GUI. | By the plan of 2026-12-26. A custom environment that calls BlueSky must be rewritten as a task. |

## 2. Rules for tests and limits

| Rule | Text | Source |
|---|---|---|
| R1 | Tests agree with BlueSky to round-off in float64. Do not choose a tolerance to make a test pass. | User |
| R2 | A limit is about 10 times the largest value measured on the recorded episodes (laptop CPU), rounded up to one digit. | Claude, approved with the limits (D16) |
| R3 | When an episode is added, apply R2 to each key again. | Learned from finding J3-3 |
| R4 | On a GPU a float difference below 1e-6 passes (`tests/backend.py`). Counters, flags and masks stay exact. | User, 2026-12-03 |
| R5 | A value whose round-off has no upper limit gets a weighted check, not a fixed limit (D10, D15). | Judge 2, then user |
| R6 | A failed test is reported as failed. A check that was not run is named "not checked". | User |

## 3. Decisions

| # | Date | Decision | Decided by | Reason and evidence |
|---|---|---|---|---|
| D1 | 2026-12-02 | float64 for all fidelity tests. float32 is an option of the code, not checked for the new tasks. | User | Project notes |
| D2 | 2026-12-03 | GPU rule R4. | User, in words | A40, job 230171: largest GPU difference 4.6e-7 deg |
| D3 | 2026-12-26 | Plan "all BlueSky Gym environments, same API", steps P0 to P9. Gym environments only; same ids with an optional namespace; tasks inside this repo. | User started the plan; the defaults were not confirmed one by one | Plan of 2026-12-26 |
| D4 | 2026-12-26 | Recorded BlueSky episodes ("golden" files) stay in git, no Git LFS. | User, by commit 3cb5afb | 36 task files, 5.40 MB; `results/golden_size_p3_turn.json` |
| D5 | 2026-12-26 | Four limits of `geo.qdrdist` against the compiled BlueSky function (`QDR_LIMIT`). A fix of `qdrdist` at equal points under `jit` is not done. | User, by commit 3cb5afb | Step P2b |
| D6 | 2026-12-26 | Task defaults of step P3: plan_waypoint creates new aircraft in each episode (the recorder calls `bs.traf.reset()`); 32 aircraft rows in sector_cr; `max_steps` inside the tasks; `average_drift` is a sum divided by a count (BlueSky: NumPy mean of a list). | Claude, proposal; committed by the user (0d2a27b), not confirmed in words | Step P3 |
| D7 | 2026-12-26 | The generators take the random numbers that BlueSky takes at each aircraft creation (`np.random.rand(n)` in `Traffic.cre`). | Claude (needed for G2) | Scenario same bits, 36 of 36 |
| D8 | 2026-12-26 | New recorder policy `turn` and a 36th episode (`gym_sector_cr_seed0_turn.npz`), because no sector_cr record reached the step limit. | Claude after judge 1; user, by commit b139e2b | Finding J1-1 |
| D9 | 2026-12-26 | The failing track test was committed as failing; no limit was changed to make it pass. | User, by commit b139e2b | R1 |
| D10 | 2026-12-26 | Track of an intruder: no fixed limit; check "track difference × recorded relative speed" in m/s. | Judge 2 recommended; user, by commit 3a00321 | Round-off grows as 1 / relative speed (1.1e-11 at 0.27 m/s); limits 7e-11, 4e-12, 6e-11 m/s |
| D11 | 2026-12-26 | Recorder: the environment name decides if the policy `goal` runs (`GOAL_ENVS`). | Claude after judge 2; user, by commit 3a00321 | Finding J2-2 |
| D12 | 2026-12-26 | 15 sector_cr limits brought to R2; `end_<field>` with no own limit takes the flight limit of the field. | Claude after judge 3; user, by commit c9bc1d4 | Finding J3-3, J3-4 |
| D13 | 2026-12-26 | "Plain JAX flight has the same bits as BlueSky" is stated as a fact of the 36 recorded episodes, not of each episode. The test stays exact on the 36 records. | Claude, proposal; user, by commit c9bc1d4; not confirmed in words | `jnp.sin` and `np.sin` differ by 1 ulp in 1,451 of 1,000,000 arguments; finding J3-1 |
| D14 | 2026-12-27 | Scenario test: exact where NumPy does not use AVX-512; limit 8e-14 where it does (`tests/backend.py`, `scenario_limit`). | User, in words ("do with your recommendation for 1") | Node cor1: `np.arcsin` 1 ulp more, 7.1e-15 deg, BlueSky on cor1 agrees with the port on cor1 (jobs 328588, 328650, 328937) |
| D15 | 2026-12-27 | Values that take the drift to a waypoint: no fixed limit; weighted checks with the recorded distance to the waypoint (`gym_replay.DriftSums`). | User, in words, for the observation ("recommendation 2"). The form for the reward, the total reward and the average drift is by Claude and is not confirmed in words. | Round-off of the bearing grows as 1 / distance. sector_cr seed 95 (109 m from the waypoint): old limits fail by 7.3 to 11.4 times, new values are at most 0.59 × the limit |
| D16 | 2026-12-27 | The limits in `tests/test_gym_tasks.py` are approved. | User, in words. The 17 limits of D15 were computed after this approval, with R2. | `results/gym_tasks_laptop_cpu_2026-12-27_p3d.json` |
| D17 | 2026-12-26 | Rendering (step P7): Pillow draws the frame, a matplotlib window shows it, no pygame; GIF with Pillow, MP4 with the Gymnasium wrapper `RecordVideo`. The picture is then not pixel-identical to BlueSky Gym. | Claude, proposal; discussed, not confirmed in words | The reference uses only lines, circles, rectangles and polygons of pygame (`core/rendering.py`) |
| D18 | 2026-12-26 | License LGPL v3, because the performance formulas and the A320 values come from OpenAP (LGPL v3). The name of the copyright holder is open. | Recorded in the project notes | BlueSky calls `openap.Drag` and `openap.FuelFlow` |

## 4. Independent checks and what was done

Each check ran on the DAIC cluster, on the code of one commit, with its own BlueSky recordings.

| Check | Commit, GPU job | Result | Findings and action |
|---|---|---|---|
| Judge 1 | 0d2a27b, 328506 (A40) | 14 of 16 claims confirmed. DAIC CPU = laptop in 527 of 527 values. BlueSky recorded again on DAIC = laptop records in 100 of 101 arrays (the time array differs). 10 of 10 mutations detected. GPU: 360 passed, 0 failed. | J1-1: the claim "each way an episode ends is in the records" was wrong (no sector_cr record reached the step limit). Action: D8. |
| Judge 2 | b139e2b, 328588 (V100, node cor1) | 6 of 6 claims confirmed; the failing track test is not a port error. GPU: 358 passed, 5 failed (scenario test on cor1). | J2-1: weighted track check. Action: D10. J2-2: recorder bug of the policy `goal`. Action: D11. J2-3: drift near a waypoint has the same property. Action: D15. J2-4: `x_r`, `y_r` limits too tight for long episodes. Action: D12. J2-5: three harmless deviations in `obs.py` (sort by another distance function, stable sort, valid mask). No action. |
| Judge 3 | 3a00321, 328650 (V100, cor1) | 5 of 7 claims confirmed, 2 partly. 13 of 13 mutations of the port detected. 248 new BlueSky episodes: scenario 0 differences, all end flags equal. | J3-1: plain JAX flight 1 ulp in the longitude, horizontal_cr seed 33. Action: D13 (cause found, claim restated; no fix is possible without a NumPy call). J3-2: scenario test on cor1. Action: D14. J3-3: 15 limits not updated after the 36th episode. Action: D12, R3. J3-4: static_obstacle `end_ax` had no limit. Action: D12. J3-5: wrong heading number in the README. Corrected. J3-6: a mutation of the test helper had no failing test. Action: unit tests of the helpers. |
| Judge 3, second run | c9bc1d4, 328937 (V100, cor1) | DAIC CPU: 364 passed, 0 failed. GPU: 359 passed, 5 failed (the 5 scenario tests of J3-2), 4 skipped. | No new finding. D14 answers the 5 failures; D14 has not run on cor1 yet. |

State of the tests on 2026-12-27, with D14 and D15: 378 passed, 0 failed on the laptop CPU
(`results/tests_laptop_cpu_2026-12-27_p3d.txt`); 5 of 5 drift mutations detected; 59 new BlueSky
episodes recorded on the laptop: scenario 0 differences, end flags equal, no value over its limit.

## 5. Facts a user of the port must know

- Equality with BlueSky is to round-off, not to the bit, in compiled JAX (`jit`). Largest differences
  on the 36 episodes: position 7.8e-14 deg, heading 3.6e-12 deg, true airspeed 6.2e-12 m/s.
- Elementary functions are not bit-reproducible between libraries and CPUs: `sin` and `cos` of JAX
  against NumPy (1 ulp in about 0.15 % of the arguments), `arcsin` of NumPy with and without AVX-512.
  BlueSky itself gives other last bits on a CPU with AVX-512.
- The track of an intruder and the drift to a waypoint are angles of small vectors. Their round-off
  grows when the relative speed or the distance goes to 0, in BlueSky too.
- The same seed gives the scenario of BlueSky Gym after `np.random.seed(seed)`.

## 6. Open points

| # | Point | Who decides |
|---|---|---|
| O1 | D6, D13, D15 (reward part), D17: confirm in words or change. | User |
| O2 | `WRAPPER_LIMIT` 2e-11 is a fixed limit, also on the track and the drift values, in the wrapper tests. It passes on the seed-0 episodes. | User |
| O3 | A check of the observation formula alone, on the recorded BlueSky state (judge 2 measured 1.2e-13 to 1.4e-13 m/s on 157 episodes). Not built. | User |
| O4 | The limits come from 36 episodes. On 59 new episodes the largest value is 0.71 × its limit (static_obstacle latitude); the drift values of static_obstacle reach 0.6 × their limit. More recorded episodes would make the limits more stable, and the data in git larger. | User |
| O5 | Fix of `geo.qdrdist` at equal points under `jit` (D5). | User |
| O6 | Name of the copyright holder (D18). | User |

## 7. Not checked (state of 2026-12-27)

- D14 and D15 on DAIC and on a GPU (laptop CPU only). The AVX-512 branch of D14 runs only on a CPU
  with AVX-512; on the laptop a unit test feeds it the NumPy answer of such a CPU by hand.
- The jit tests of the 5 episodes with a 1-ulp scenario difference on the CPU of node cor1 (on the
  GPU of that node they pass with R4).
- float32 for the new tasks. The density mode "uniform" of sector_cr. sector_cr multi agent with
  another agent count than 10. Rendering. Speed. A model trained in BlueSky Gym, run in the port (G4).
- A multi-agent record with a low relative speed (the recorder has no turn policy for it).
- The 55 tests marked `slow` are not in the default run.
- Which sine routine JAX uses on a CPU.

## 8. Scope of the final check

A final check must test G1 to G6 on the released code, on a machine other than the laptop:

1. Each environment against new BlueSky recordings (new seeds, each policy, each way an episode
   ends), CPU and GPU, with the rules R1 to R5.
2. The API: the calls, ids, spaces and keys of BlueSky Gym, by running the same user script on both.
3. A model trained in BlueSky Gym, evaluated in both simulators (G4).
4. The speed claim, each simulator in its own process, compile time apart (G5).
5. Mutations of the port code and of the test helpers: each one must make a test fail.
6. Each row of sections 3 and 6 of this file: is the decision still right on the final code?
