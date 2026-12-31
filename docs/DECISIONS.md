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
| G2 | For the same seed, each environment gives the same scenario as BlueSky Gym, when each reset is followed by at least one update. Two resets with no update are excluded (D19/C1): BlueSky keeps queued route commands and gives an intruder a third waypoint. Examples: `main.py` with `TRAIN = False` and with `TRAIN = True` (first training episode), and an SB3 evaluation after an automatic reset. The port starts each reset with two. | Same bits on CPUs without AVX-512; 1 ulp in 3 of 36 old scenarios on a CPU with AVX-512 (D14). Merge: 10 of 10 recorded scenarios, and the decision-B seed tests. |
| G3 | The flight, the observation, the reward and the end flags are those of BlueSky Gym, to round-off in float64. | Checked for the competition environment and 6 Gym tasks (36 old + 10 merge records). Merge keeps the plain-JAX exceptions for `hdg`, `ap_trk`, `tgt_hdg` (D23) and for `curlegdir`, `lat`, `lon`, `turndist` and `intruder_position_after_route_end` (D29), plus the float64 `faf_reached` difference (D25). descent and vertical_cr are not ported. |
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
| D5 | 2026-12-26 | Four limits of `geo.qdrdist` against the compiled BlueSky function (`QDR_LIMIT`). A fix of `qdrdist` at equal points under `jit` is not done (replaced by D34: fix it in a separate step). | User, by commit 3cb5afb | Step P2b |
| D6 | 2026-12-26 | Task defaults of step P3: plan_waypoint creates new aircraft in each episode (the recorder calls `bs.traf.reset()`); 32 aircraft rows in sector_cr; `max_steps` inside the tasks; `average_drift` is a sum divided by a count (BlueSky: NumPy mean of a list). | Claude, proposal; committed by the user (0d2a27b); confirmed by the user in words, D30 | Step P3 |
| D7 | 2026-12-26 | The generators take the random numbers that BlueSky takes at each aircraft creation (`np.random.rand(n)` in `Traffic.cre`). | Claude (needed for G2) | Scenario same bits, 36 of 36 |
| D8 | 2026-12-26 | New recorder policy `turn` and a 36th episode (`gym_sector_cr_seed0_turn.npz`), because no sector_cr record reached the step limit. | Claude after judge 1; user, by commit b139e2b | Finding J1-1 |
| D9 | 2026-12-26 | The failing track test was committed as failing; no limit was changed to make it pass. | User, by commit b139e2b | R1 |
| D10 | 2026-12-26 | Track of an intruder: no fixed limit; check "track difference × recorded relative speed" in m/s. | Judge 2 recommended; user, by commit 3a00321 | Round-off grows as 1 / relative speed (1.1e-11 at 0.27 m/s); limits 7e-11, 4e-12, 6e-11 m/s |
| D11 | 2026-12-26 | Recorder: the environment name decides if the policy `goal` runs (`GOAL_ENVS`). | Claude after judge 2; user, by commit 3a00321 | Finding J2-2 |
| D12 | 2026-12-26 | 15 sector_cr limits brought to R2; `end_<field>` with no own limit takes the flight limit of the field. | Claude after judge 3; user, by commit c9bc1d4 | Finding J3-3, J3-4 |
| D13 | 2026-12-26 | "Plain JAX flight has the same bits as BlueSky" is stated as a fact of the 36 recorded episodes, not of each episode. The test stays exact on the 36 records. | Claude, proposal; user, by commit c9bc1d4; confirmed by the user in words, D30 | `jnp.sin` and `np.sin` differ by 1 ulp in 1,451 of 1,000,000 arguments; finding J3-1 |
| D14 | 2026-12-27 | Scenario test: exact where NumPy does not use AVX-512; limit 8e-14 where it does (`tests/backend.py`, `scenario_limit`). | User, in words ("do with your recommendation for 1") | Node cor1: `np.arcsin` 1 ulp more, 7.1e-15 deg, BlueSky on cor1 agrees with the port on cor1 (jobs 328588, 328650, 328937) |
| D15 | 2026-12-27 | Values that take the drift to a waypoint: no fixed limit; weighted checks with the recorded distance to the waypoint (`gym_replay.DriftSums`). | User, in words, for the observation ("recommendation 2"). The form for the reward, the total reward and the average drift is by Claude; confirmed by the user in words, D30. | Round-off of the bearing grows as 1 / distance. sector_cr seed 95 (109 m from the waypoint): old limits fail by 7.3 to 11.4 times, new values are at most 0.59 × the limit |
| D16 | 2026-12-27 | The limits in `tests/test_gym_tasks.py` are approved. | User, in words. The 17 limits of D15 were computed after this approval, with R2. | `results/gym_tasks_laptop_cpu_2026-12-27_p3d.json` |
| D17 | 2026-12-26 | Rendering (step P7): Pillow draws the frame, a matplotlib window shows it, no pygame; GIF with Pillow, MP4 with the Gymnasium wrapper `RecordVideo`. The picture is then not pixel-identical to BlueSky Gym. | Claude, proposal; discussed, not confirmed in words. The decision waits for step P7 (D30). **Replaced by D52** | The reference uses only lines, circles, rectangles and polygons of pygame (`core/rendering.py`) |
| D18 | 2026-12-26 | License LGPL v3, because the performance formulas and the A320 values come from OpenAP (LGPL v3). The name of the copyright holder is open. | Recorded in the project notes | BlueSky calls `openap.Drag` and `openap.FuelFlow` |
| D19 | 2026-12-27 | C1: do not copy BlueSky's two-reset leftover command queue. G2 excludes each reset-reset-without-update and names examples (the list was completed after finding J4-4); every other reset starts a fresh two-waypoint route. | User, in words (C1) | Reports `53dfdadebc5d12ce` and `76fed2c746a21cd1`: queued `addwpt`/`dest` gives `[fix, fix, dest]`; the port test fixes two waypoints and advancing streams. |
| D20 | 2026-12-27 | Merge uses static OpenAP phase CR (`perf.CR = 4`) and segment-2 thrust. `phase` is keyword-only in `perf.update` and `kinematics.substep`; the old default branch is unchanged. | User, P4 v3 (A) | `results/p4_merge_weighted_corrected.json`; strict old-task fingerprint: 37,878 arrays, 0 differences. Segment 1 changes the flight at low speed (report `76fed2c746a21cd1`). |
| D21 | 2026-12-27 | Decision B: integer seeds give `random.Random(seed)` and the BlueSky NumPy stream; a `random.Random` is used as-is; a NumPy `Generator` supplies one integer; `RandomState` raises `TypeError`. The generic wrapper is unchanged; wrapper seed parity comes in P6 (D35). | User, P4 v3 (B) | `tests/test_merge.py`; 10 of 10 merge scenario records. |
| D22 | 2026-12-27 | Keep the ten merge golden files in git. Measured size: 4,404,740 bytes (4.40474 MB); the golden directory has 91 files and 36,020,521 bytes. | User, P4 v3 (D), extending D4 | `tests/golden/gym_merge_*.npz`; measured with `os.path.getsize`. |
| D23 | 2026-12-27 | Exception to D13 for the merge plain-JAX heading fields `hdg`, `ap_trk` and `tgt_hdg`. The other plain-JAX exceptions of merge and all numeric limits are in D29. | User, P4 v3 (E); numeric limits: D29 | `results/p4_merge_weighted_corrected.json`: plain heading maximum 8.185e-12 deg on the ten golden records; extended measurement in `results/p4_extended40_limits.json`. |
| D24 | 2026-12-27 | Add the two intruder weighted checks: heading error × frozen waypoint distance, and post-route position error × frozen distance / distance flown since route end. Subtract the position error of the last LNAV-on row. | User, P4 v3 (E), for the two checks; numeric limits: D29 | `gym_replay.MergeRouteChecks`; corrected measurement: heading 1.49234e-7 m, post-route position 7.05430e-10 m; the first R2 limits were 2e-6 and 8e-9 m, replaced by the limits of D29. |
| D25 | 2026-12-27 | Port `faf_reached` stays float64 in the declared observation space. BlueSky records int64; the dtype is preserved in the merge record metadata. | User, P4 v3 (F) | `tests/test_merge.py::test_merge_records_have_vnav_off_and_reference_faf_dtype`. |
| D26 | 2026-12-27 | Correction of the P1 unit error: `kwikqdrdist` returns NM. Merge fix/runway rules are strictly below 10 NM and 20 NM, and intrusion is strictly below 4 NM, not km. | Claude correction required by the reference and P4 v3 | `bluesky_gym/envs/merge_env.py`; reports `375c605a051f70b8` and `53dfdadebc5d12ce`; exact-boundary tests. |
| D27 | 2026-12-27 | Extended P4 measurement: random seeds 100–139 and zero seeds 0–39 over all recorded updates. Random seed 134 ends naturally at 450 updates. Pure-R2 values and no-tightening proposals are recorded; this measurement changed no test limit. The limits were applied in D28 and approved in D29. | User, code-judge verdict | `results/p4_extended40_limits.json` and `.txt`; raw zero/random measurements and `results/p4_random40_records.json`. |
| D28 | 2026-12-27 | The no-tightening proposed merge limits are applied in `tests/test_gym_tasks.py`; all 90 raw episodes pass against the applied limits. The limits come from the same 90 episodes. | Applied by the agent of step P4 and committed by the user (2073c27); approved after that commit, in D29 | `results/p4_extended40_approved.json`; applied values checked against `results/p4_extended40_limits.json`. |
| D29 | 2026-12-27 | The merge limits in `results/p4_extended40_limits.json` are approved. The plain-JAX exception to D13 is also approved for merge `curlegdir`, `lat`, `lon`, `turndist` and `intruder_position_after_route_end`. The heading fields stay under D23. | User, in words ("I approve the merge limits in results/p4_extended40_limits.json. I also approve a plain JAX exception for curlegdir, lat, lon, turndist and intruder_position_after_route_end.") | `results/p4_extended40_limits.json`; the applied values did not change (D28). Five observation limits are replaced by D37. |
| D30 | 2026-12-27 | D6, D13 and D15 are confirmed, D15 with its form for the reward, the total reward and the average drift. D17 (rendering) waits for step P7. | User, in words (O1) | Rows D6, D13, D15, D17 |
| D31 | 2026-12-27 | `WRAPPER_LIMIT` stays 2e-11. | User, in words (O2) | `tests/test_gym_tasks.py` |
| D32 | 2026-12-27 | The separate check of the observation formula on the recorded BlueSky state is not built. | User, in words (O3) | O3 |
| D33 | 2026-12-27 | No new golden files. Before release, measure 40 new random episodes for each of the 5 older tasks (plan_waypoint, static_obstacle, sector_cr, sector_cr multi agent, horizontal_cr). | User, in words (O4) | Not started |
| D34 | 2026-12-27 | Fix `geo.qdrdist` at equal points, as a separate step, with the strict comparison. Stop if an old result changes. Replaces the second sentence of D5 (no fix). | User, in words (O5) | Not started |
| D35 | 2026-12-27 | In step P6, `reset(seed=n)` gives the BlueSky scenario of seed n, and a later `reset()` continues the same random streams. Then the sentence "the generic wrapper is unchanged" of D21 no longer holds. | User, in words (O8) | Not started |
| D36 | 2026-12-27 | Policy comparison: `MergeEnv-v0`, seeds 0 to 999, float64, both simulators on the same machine. First a test of 10 episodes in BlueSky. **Updated the same day:** the policy is a new SAC model, trained in BlueSky Gym on the present environment, just before release. The user starts the training. It replaces "the existing SAC policy". | User, in words (O10, twice) | Not started. The existing model of 2024-07-26 was trained on another environment (finding J4-5, note at O10) |
| D37 | 2026-12-27 | Five merge limits: `obs_x_r` 2e-12 (was 9e-14), `obs_y_r` 2e-12 (4e-13), `obs_vx_r` 3e-10 (5e-11), `obs_vy_r` 4e-10 (6e-11), `obs_intruder_distance` 5e-12 (7e-13). No other limit changes. | User, in words (O11) | Source: seed 364, policy random (episode found by the P4 final judge, recorded again by Claude). R2 on its values 1.163e-13, 1.726e-13, 2.567e-11, 3.823e-11 and 4.484e-13. `results/p4_seed364_limits.json` |
| D38 | 2026-12-27 | Very small headings: the README names the difference; the port does not copy it. BlueSky rejects a heading text with an exponent (a value other than 0 below 1e-4 deg) and keeps the old target. | User, in words (O13) | Finding J4-3; measured again by Claude: 5e-05 and 9.9e-05 rejected, 0.0002 accepted |
| D39 | 2026-12-27 | The flight, decision and wrapper tests start from the recorded scenario. The generator keeps its own test (`test_generator_gives_the_scenario_of_bluesky`). | User, in words (O15) | No measured laptop value changes: 5,752 values on 46 episodes, 0 different (`results/p4_recorded_scenario_compare.json`) |
| D40 | 2026-12-30 | Plan P5 (v4), decisions A to E: A: descent makes a new aircraft at each reset, named in the README. B: separate new functions, the old ones are not touched. C: the 24 golden episodes and the four new policies. D: stop between P5a and P5b. E: the port does not clip the action. | User, in words ("Decisions A to E are approved") | Plan judge: yes to each; `scratch/p5/plan-p5.md`, section 6 |
| D41 | 2026-12-30 | P5a: the new vertical flight gives the zeros of NumPy (-0.0 where a switch is off and the difference is negative), with a select and `copysign` in place of a product with a bool. | Claude, needed for "the same bytes" of the plan | XLA makes a select of such a product, also in plain JAX: 316 of 4,734 cases gave +0.0 for the vertical speed. The old `substep` has the same difference in `ax` and is not changed (B). |
| D42 | 2026-12-30 | Plain JAX exception above 35,000 ft: `jnp.log` and `jnp.exp` differ from NumPy in the last bit for some arguments. Limit 3e-15 relative, maximum thrust only (`PLAIN_HIGH`). | User, in words (O17) | Record: 1 case, 2.6e-16. 70,000 more random cases: largest 9.4e-16 (another value, not under this limit), no case below 35,000 ft. The user gave as reason a review by an LLM judge. The judge reviewed the plan (v1 to v3), which named this point; no judge text on the P5a code or numbers is in the repo. The next judge must check them. |
| D43 | 2026-12-30 | Limits `LIMIT` and `LEVEL_LIMIT` of `tests/test_vertical.py`: R2 on the larger value of the record and of the 70,000 more cases. | User, in words (O18) | `results/p5a_vertical_measure.txt`. The user gave as reason a review by an LLM judge. The judge reviewed the plan (v1 to v3), which named this point; no judge text on the P5a code or numbers is in the repo. The next judge must check them. |
| D44 | 2026-12-30 | Browser viewer, step P6b, right after P6. Competition task first, then the vertical tasks (side view). It has: editing before and during the flight; a robustness number over variations of the scenario with the flights themselves visible, not only the number; a warning when a scenario is outside the training range, and failures of the agent shown as they are; a comparison of BlueSky and hijax-bluesky for the BlueSky authors. Lidar and shield stay out of hijax-bluesky; an agent that needs them connects from outside, as in `hijax-cross-test`. Later, perhaps: a 3D view (user, 2026-12-30). | User, in words (O19) | Not started. Existing comparison: single agent, seed 42, 50 of 50 flights equal on the same laptop (`~/PycharmProjects/hijax-cross-test/README.md`) |
| D45 | 2026-12-30 | P5b: one module `tasks/vertical.py` with `DescentTask` and `VerticalCRTask` (the first with five intruders and another start). `gen.creconfs` does not change: BlueSky uses the altitude difference only for the speed conversion, so the caller gives the altitude of the new aircraft; the vertical speed is the new function `gen.conflict_vertical_speed`. | Claude, plan P5b items 3 and 4 | 4,060 resets of BlueSky: 0 with other bytes, 0 with another random stream position. 100,000 random inputs: 0 other bytes than `creconfs` of 25ed8c4 |
| D46 | 2026-12-30 | The 30 updates of a decision are unrolled, as in the other tasks, not a `lax.scan`. | Claude | vertical_cr, laptop CPU, one thread, batch 256: 13,703 against 10,277 decisions/s; one compilation 10.7 s against 3.1 s; the same altitudes |
| D47 | 2026-12-30 | The replay helper of the tests compiles each function one time per task (`gym_replay.function`, key `Task.jit_key`), not one time per episode. | Claude | The compiled program is the same; only the time of the suite changes |
| D48 | 2026-12-30 | A small golden file `resets_vertical_cr.npz` (8 starts, 3,998 bytes): BlueSky starts for seeds where a random draw is at the edge of its range. It is not one of the 24 files of decision C. | Claude, after the mutations | Two mutations survived: a range that is wrong by 1 changes 1 to 66 of 3,000 seeds, and none of the seeds of the records. With the file all 75 mutations are caught (`results/p5b_mutations.json`) |
| D49 | 2026-12-30 | Plain JAX exception of vertical_cr: longitude, limit 2e-14 deg (`PLAIN_FLIGHT_LIMIT` in `tests/test_vertical_tasks.py`). | User, in words (O21) | R2 on the largest measured value, 1.7e-15 deg (9 of 52 episodes, one intruder each, never the agent); cause in O21 and `results/p5b_limits.txt` |
| D50 | 2026-12-30 | Limits under `jit` of descent and vertical_cr (`FLIGHT_LIMIT`, `STEP_LIMIT` in `tests/test_vertical_tasks.py`): R2 on 104 episodes (24 golden, 80 more). Phase, speed limits, capture flag, altitude, heading, reward, end flags, intrusions and final altitude have no tolerance on a CPU. | User, in words (O20), after a table of the limits in the terminal | `results/p5b_limits.txt`, `results/p5b_measure104.json`. Largest position limit 3e-13 deg. Measured on the laptop CPU only |
| D51 | 2026-12-30 | The DAIC runs (GPU, CPU with AVX-512) of P5 come at the end of the port, not after each step, to make the port faster. | User, in words | Consequence, noted by Claude: a problem that only a GPU or a CPU with AVX-512 shows is found late. Until then the claims for descent and vertical_cr are for the laptop CPU. The same day the user asked for the commands to start the runs now: `scripts/daic_gpu.sbatch`, `scripts/daic_cpu.sbatch` |
| D52 | 2026-12-31 | Rendering packages (step P7), all optional. Extra `render`: Pillow draws each frame and writes the GIF, `imageio-ffmpeg` writes the MP4. Extra `window`: `pygame-ce` shows the frames in a smooth desktop window (`render_mode="human"`). Pillow draws the picture in each case, so there is one drawing code. Replaces D17: no matplotlib window, no `RecordVideo` as the main way (moviepy 2.2.1 needs Pillow < 12; 13.0.0 is installed). The picture is not pixel-identical to BlueSky Gym. | User, in words: the proposal, "also add the pygame-ce". Claude: the window replaces the one of matplotlib, two extras, one drawing code | PyPI, 2026-12-31: pygame 2.6.1 has no Linux package for Python 3.14; pygame-ce 2.5.9 and Pillow 13.0.0 have one. pygame-ce and pygame use the same import name `pygame`: do not install both in one environment (BlueSky Gym needs pygame). Not installed, not tested |
| D53 | 2026-12-31 | A flight file (P7): one small file per flight with the positions, headings, altitudes, zones, rewards, seed, edits with their times, and the version. A flight of a computer without a screen is drawn or replayed elsewhere without a new simulation. The browser viewer (P6b) has two levels: (1) replay, one web page that opens a flight file, nothing to install, works offline; (2) live, one command, needs hijax-bluesky. Buttons to download the video and the scenario. New order: P6, P7, P6b, P8, P9 (changes "right after P6" of D44). | Requirement of the user, in words: the browser option "as accessible as possible and easy to use". Levels, file and order: proposal of Claude; the user went on with it and did not object, not confirmed word by word | Not started. Size guide: the 24 golden flights of P5b take 5,810,681 bytes, about 0.24 MB each. The format of a video made by the browser depends on the browser; the Python command gives the same MP4 everywhere |
| D54 | 2026-12-31 | Requirements of the browser viewer (P6b), in this order. (1) Replay page: one file can hold many flights; a list with a small picture, task, seed, result, reward and flight time; filters and sorting (for example only failures); next and previous; a time bar with the events. (2) Comparison: the original and the changed flight on one map, played together, with the first decision where the agent acts differently and the change in reward and result. Variations flown before, for example on a cluster, are in the same file, so no installation is needed to look at them. (3) Live mode: edit the scenario, the agent flies it; needs hijax-bluesky. The page uploads nothing. One file may hold fewer than 1,000 flights; the number is **open**. | User, in words: "record it", "perhaps for the browser can have less than 1000" flights, "plan in progress" | Not started. Measure in P7: the size of a flight in the file (guide 0.24 MB, from test files that hold more data than a viewer needs), then choose the number of flights |

## 4. Independent checks and what was done

The P3 checks ran on the DAIC cluster, on the code of one commit, with their own BlueSky recordings.
The P4 reports are plan reviews and local scratch measurements; they did not run on DAIC.

| Check | Commit, GPU job | Result | Findings and action |
|---|---|---|---|
| Judge 1 | 0d2a27b, 328506 (A40) | 14 of 16 claims confirmed. DAIC CPU = laptop in 527 of 527 values. BlueSky recorded again on DAIC = laptop records in 100 of 101 arrays (the time array differs). 10 of 10 mutations detected. GPU: 360 passed, 0 failed. | J1-1: the claim "each way an episode ends is in the records" was wrong (no sector_cr record reached the step limit). Action: D8. |
| Judge 2 | b139e2b, 328588 (V100, node cor1) | 6 of 6 claims confirmed; the failing track test is not a port error. GPU: 358 passed, 5 failed (scenario test on cor1). | J2-1: weighted track check. Action: D10. J2-2: recorder bug of the policy `goal`. Action: D11. J2-3: drift near a waypoint has the same property. Action: D15. J2-4: `x_r`, `y_r` limits too tight for long episodes. Action: D12. J2-5: three harmless deviations in `obs.py` (sort by another distance function, stable sort, valid mask). No action. |
| Judge 3 | 3a00321, 328650 (V100, cor1) | 5 of 7 claims confirmed, 2 partly. 13 of 13 mutations of the port detected. 248 new BlueSky episodes: scenario 0 differences, all end flags equal. | J3-1: plain JAX flight 1 ulp in the longitude, horizontal_cr seed 33. Action: D13 (cause found, claim restated; no fix is possible without a NumPy call). J3-2: scenario test on cor1. Action: D14. J3-3: 15 limits not updated after the 36th episode. Action: D12, R3. J3-4: static_obstacle `end_ax` had no limit. Action: D12. J3-5: wrong heading number in the README. Corrected. J3-6: a mutation of the test helper had no failing test. Action: unit tests of the helpers. |
| Judge 3, second run | c9bc1d4, 328937 (V100, cor1) | DAIC CPU: 364 passed, 0 failed. GPU: 359 passed, 5 failed (the 5 scenario tests of J3-2), 4 skipped. | No new finding. D14 answers the 5 failures; D14 has not run on cor1 yet. |

| P4 report `53dfdadebc5d12ce` | Plan review, no code commit | Plan not ready; 12 findings | Recorder `goal` failed on merge; seed/global-RNG semantics; double-reset queue; static-phase proof; route/dest and vertical coverage; CR speed/axmax rules; observation contract and dtype; replay and boundary gaps. Actions: recorder policies, D19-D26, focused tests and replay checks. |
| P4 report `375c605a051f70b8` | Plan review, no code commit | Plan ready after changes; 13 findings | Plain-JAX heading exception; fail-open comparators and incomplete old-state/wrapper proof; seed test and weak default episode; route replay and raw/wrapped waypoints; weighted heading; NM units; dtype; DAIC manifest. Actions: strict tools, D20-D26, merge manifest and tests. |
| P4 report `76fed2c746a21cd1` | Plan review, no code commit | Numbered findings | Segment 1 changes low-speed flight; signed-zero equality; comparator gaps; complete state/public-wrapper coverage; wrapper seed rationale; C1 exclusion; atomic golden integration and test order; backend scope. Actions: D19-D26, strict comparisons, fixed manifests and synthetic tests. |
| P4 report `ed75c7f8dfc7127f` | Plan review, no code commit | Plan ready after changes; 10 findings | Segment-1 low-speed flight; seed-3 near-waypoint amplification; frozen-distance and post-route checks; last-waypoint/too-close mutations; exact thresholds; VNAV; `RandomState`; fingerprint gaps; route initialization and fixed file list. Actions: D19-D26, weighted replay, synthetic route tests and fixed manifests. |
| P4 code judge, 2026-12-27 | Working-tree review; the judge ran tests in a copy | Changes needed; final score 8/10; 6 findings | Padding rows counted as intrusions; random-episode JIT limits too tight (`selspd` 9.2x, `distflown` 2.1x, `obs_waypoint_distance` 1.3x); the first plain-JAX check covered 300 of 500 updates and under-reported failures; C1 cases were not named; the golden file check used counts; array altitudes bypassed `check_phase`. Actions completed: mask padding and add a three-real-aircraft regression, reject array altitudes, compare golden names, and name both C1 cases. Extended measurement (10 golden + 40 zero + 40 random, all recorded updates): golden 0 failures; zero 9 plain-flight failures over 500 updates (12, 16, 18, 20, 23, 26, 30, 34, 35); random 21 episodes over old limits (14 JIT flight, 16 JIT steps, 8 plain flight, with overlaps). Seeds 102, 106, 109 and 114 reproduce the judge's first-16 result. Old, pure-R2 and proposed values are in `results/p4_extended40_limits.json` and `.txt`; the proposed limits are applied and pass all 90 raw episodes (D28, `results/p4_extended40_approved.json`); the user approved them in D29. |
| P4 final judge, 2026-12-27 | 2073c27, text of 2661a8d; laptop | No port error in the flight. "P4 can be closed after the listed changes"; nothing blocks P5. 320 new BlueSky episodes (155,070 updates): scenario 0 differences, end flags and counts equal; `jit` 319 of 320 inside the limits; plain JAX 54 of 54 episodes inside. Default suite 452 passed, slow merge tests 10 of 10. Mutations: 17 of 17 reported ones caught, 21 of 24 new port ones, 0 of 8 test-helper ones. | J4-1: limit of `obs_x_r` too tight (seed 364 random, 1.16e-13 against 9e-14): O11. J4-2: no test fails when `MergeRouteChecks` gives 0: O12. J4-3: BlueSky rejects a heading command below 1e-4 deg: O13. J4-4: the C1 list leaves out the first training episode of `main.py` with `TRAIN = True`: O14. J4-5, J4-6: the notes at O10 and O8 were wrong or incomplete: corrected there. J4-7, J4-8: README numbers and texts: O14. J4-9: the ownship shares the wide heading limit of the intruders (2e-7 deg); the plain JAX tests cover it: no action. Checked again by Claude: J4-1 (same value), J4-3 (5e-05 and 9.9e-05 rejected, 0.0002 accepted), seed 310, and J4-2, J4-4, J4-5 by reading the code. |
| P4 GPU check, 2026-12-27 | 2073c27, 333704 (RTX PRO 6000, node gpu55) | GPU: 442 passed, 0 failed, 4 skipped, 65 deselected; all 50 merge tests passed. 46 episodes on the GPU: 138 of 138 parts pass R4, end flags and counts equal. Fingerprint: CPU 21 of 21 equal bits; GPU 21 of 21 counters and flags. The missing passes come from stable-baselines3, not installed there. CPU of the node, 46 episodes: 18 of 184 parts over a laptop limit, in 9 episodes. | Closes O9. The 9 episodes are among the 12 whose scenario differs by 7.1e-15 deg on this node (D14): O15. |
| P4 AVX-512 suite, 2026-12-28 | c8f2bf6, 334300 (CPU of node gpu55, `AVX-512: True`) | 452 passed, 2 failed, 4 skipped, 65 deselected. The generator test and all flight, decision and wrapper tests that ran passed. Failed: plain JAX `vcas2tas` and `vcasormach2tas` in `test_speed_conversions`, 15 of 2,007 values, largest 4.318e-12 m/s, limit 0. | The test gives a NumPy array, so NumPy computes the power in `aero.vcas2tas`. NumPy 2.5.5 has a separate AVX-512 version of `power`. Laptop check by Claude: the NumPy power moved down by 1 ulp gives 4.318e-12 m/s at 14.52 m/s; with JAX input all 2,007 values are equal to BlueSky. `kinematics.create` changes its inputs to JAX arrays first. Not confirmed on gpu55. Action: O15. |
| P4 AVX-512 suite, second run, 2026-12-30 | 25ed8c4, 347839 (CPU of node gpu54, Xeon 6724P, `AVX-512: True`) | 454 passed, 0 failed, 4 skipped (stable-baselines3 not installed), 65 deselected. | Cause confirmed: `vcas2tas` and `vcasormach2tas` with NumPy input: 15 of 2,007 values differ, largest 4.318e-12 m/s at 14.52 m/s; with JAX input 0 differ. Closes O15. |
| P5 plan judge, 2026-12-30 | Plan v1, base 25ed8c4; laptop | "Plan ready after changes", 8 findings. 36 BlueSky episodes (52,440 updates): the rules with its corrections give 19 values per update with 0 differences. | J5-1: the IC speed limits in the plan were wrong (BlueSky uses the en-route limits). J5-2: `jit` moves the phase limits, because XLA changes a division by a constant into a multiplication; an optimization barrier on the divisor gives 0 differences (repeated by Claude on a CPU). J5-3: `task_fingerprint.py` does not hold merge. J5-4: two facts of the plan were too narrow. J5-5 to J5-8: missing rules, tests and coverage. All accepted in plan v2. Same judge on v2: "ready after small changes", 6 findings (N1: -0.0 is on the vertical speed, not the altitude; N2: capture and threshold cases missing; N3 to N6: small test and order points), all accepted in plan v3. Same judge on v3: "P5a can start" after text changes, 4 findings (N7: a second -0.0 case; N8: `--strict` for both comparison scripts; N9: new against old functions is a measured limit, not equal bits; N10: points an agent must guess), all accepted in plan v4. |
| P5a, own check of Claude, 2026-12-30 (no judge yet) | Working tree on 193ebf4; laptop | 7,202 one-step cases of BlueSky (`primitives3.npz`), with 1 s and 5 s. Plain JAX: the same bytes, except 1 maximum thrust above 35,000 ft (O17). `jit`, `vmap`, `scan`: phase, speed limits, capture flag, target altitude, autopilot vertical speed and new altitude have the same bytes. Level flight, new against old functions at 0 m, 350 m and 10,000 m: same bits in plain JAX, 8.4e-14 relative with `jit`. 485 tests pass, 0 failed; 65 slow tests not run. Old results: 0 differences (44,700 task arrays with merge, 21 of 21 flights, 23,060 wrapper arrays). | Mutations: 50 of 51 caught; the other one cannot change a result. `results/p5a_final_check.txt`, `p5a_mutations.json`, `p5a_vertical_measure.txt` |

State of the tests on 2026-12-27, with D14 and D15: the P3 run was 378 passed, 0 failed on the
laptop CPU (`results/tests_laptop_cpu_2026-12-27_p3d.txt`); 5 of 5 drift mutations detected; 59
new BlueSky episodes recorded on the laptop: scenario 0 differences, end flags equal, no value
over its limit.

P4 final run: 452 passed, 0 failed, 65 deselected, 564.84 s on the laptop CPU
(`results/tests_laptop_cpu_2026-12-27_p4.txt`). The 65 deselected tests are marked `slow`. The
mutation harness caught 17 of 17 mutations (`results/p4_mutations.json`). Final strict checks:
37,878 task arrays, 21/21 flight episodes and 23,060 wrapper arrays, all with 0 differences
(`results/p4_final_strict.txt`).

After O11 to O15 (2026-12-28, laptop CPU, `src` not changed): 464 passed, 0 failed, in four parallel
parts, and the 65 slow tests passed (`results/tests_laptop_cpu_2026-12-28_p4_o15.txt`). 12 tests are
new. The 8 helper mutations of the judge are caught, and 2 more (`results/p4_helper_mutations.json`).
The 320 episodes of the judge are inside the limits of D37 (`jit` decisions).

After P5b (2026-12-30, laptop CPU): 104 BlueSky episodes of descent and vertical_cr, 185,580 updates and
6,186 decisions. `jit`: phase, speed limits, capture flag, altitude, reward, end flags, counts: 0 differences.
Plain JAX: 0 differences, but the longitude of one intruder in 9 of 52 vertical_cr episodes (O21).
Full suite: 587 passed, 0 failed (laptop CPU, 2 processes, 500 s); the 24 slow tests of the two tasks passed too.
Strict comparisons with 25ed8c4 after the last change in `src`: 44,700 task arrays, 21/21 flight episodes and 23,060
wrapper arrays, 0 differences (`results/p5b_final_check.txt`, checksum of `src` dcab6f6995646400). 75 of 75 mutations
caught (`results/p5b_mutations.json`).

## 5. Facts a user of the port must know

- Equality with BlueSky is to round-off, not to the bit, in compiled JAX (`jit`). Largest differences
  on the 36 episodes: position 7.8e-14 deg, heading 3.6e-12 deg, true airspeed 6.2e-12 m/s.
- Elementary functions are not bit-reproducible between libraries and CPUs: `sin` and `cos` of JAX
  against NumPy (1 ulp in about 0.15 % of the arguments), `arcsin` of NumPy with and without AVX-512.
  BlueSky itself gives other last bits on a CPU with AVX-512.
- The track of an intruder and the drift to a waypoint are angles of small vectors. Their round-off
  grows when the relative speed or the distance goes to 0, in BlueSky too.
- The same seed gives the scenario of BlueSky Gym after `np.random.seed(seed)`. Merge also uses
  `random.Random(seed)` and the 20 NumPy ADS-B draws (D21).
- Merge JIT maxima on the ten records: latitude 3.5911e-11 deg, longitude 1.3092e-11 deg, heading
  1.8684e-8 deg, TAS 3.6948e-13 m/s. The route-weighted maxima are 1.49234e-7 m (heading) and
  7.05430e-10 m (post-route position). See `results/p4_merge_weighted_corrected.json`.
- The final 46-episode measurement is `results/gym_tasks_laptop_cpu_2026-12-27_p4.json` (329 s).
  Its old-36 subset has 0 differences from the P3 measurement, and the ten merge records have 0
  differences in all common measured parts; see `results/p4_measurement_compare.json`.
- Final strict current-source checks: 37,878 old-task arrays with 0 differences, 21 of 21 flight
  episodes with equal state bits, and 23,060 wrapper arrays with 0 differences. See
  `results/p4_final_strict.txt` and `results/fingerprint_p4_final.json`.
- The first zero-40 scratch check covered 300 updates and reported six plain-JAX failures. The
  extended all-update check reports nine zero-seed plain-flight failures over 500 updates
  (12, 16, 18, 20, 23, 26, 30, 34, 35), including `lat`, `lon` and `turndist`. All 40 zero JIT
  flight and decision checks pass. The random-40 measurement has 21 episodes over the old limits;
  see `results/p4_extended40_limits.json`. The proposed limits are applied (D28) and approved
  (D29); all 90 raw episodes pass against them (`results/p4_extended40_approved.json`).
  The first check is retained in `results/p4_zero40_limits.json`.

## 6. Open points

| # | Point | Who decides |
|---|---|---|
| O1 | D17 (rendering): confirm or change in step P7. D6, D13 and D15 are confirmed (D30). **Closed: D52.** | Closed |
| O2 | `WRAPPER_LIMIT` 2e-11 is a fixed limit, also on the track and the drift values, in the wrapper tests. It passes on the seed-0 episodes. **Closed: it stays 2e-11 (D31).** | Closed |
| O3 | A check of the observation formula alone, on the recorded BlueSky state (judge 2 measured 1.2e-13 to 1.4e-13 m/s on 157 episodes). **Closed: not built (D32).** | Closed |
| O4 | The limits come from 36 episodes. On 59 new episodes the largest value is 0.71 × its limit (static_obstacle latitude); the drift values of static_obstacle reach 0.6 × their limit. More recorded episodes would make the limits more stable, and the data in git larger. **Decided (D33): no new golden files; 40 new random episodes for each of the 5 older tasks before release. Not started.** | Work before release |
| O5 | Fix of `geo.qdrdist` at equal points under `jit` (D5). **Decided (D34): fix it in a separate step with the strict comparison; stop if an old result changes. Not started.** | Separate step |
| O6 | Name of the copyright holder (D18). | User |
| O8 | Public wrapper way to obtain the BlueSky scenario of an integer seed for merge (`reset(seed=3)` does not equal `generate(3)` today). **Required before release** (user, 2026-12-27). **Decided (D35): `reset(seed=n)` gives the BlueSky scenario of seed n, a later `reset()` continues the streams. Not started.** Note of Claude: this moves the scenarios that a seeded wrapper of an older task gives today, so the strict wrapper comparison of P6 must separate this wanted change from other changes. Added after judge finding J4-6: the vector and SB3 wrappers draw from a scenario pool with JAX keys and need their own seed rule; the competition wrapper already gives the reference scenario and must not move; merge needs two streams (`random` and NumPy); for plan_waypoint the second scenario after seed 3 is not that of BlueSky today (measured by the judge, not repeated). | Step P6 |
| O9 | GPU run of merge on DAIC. **Closed: job 333704, 0 failures, all 46 episodes pass R4 (section 4).** The result files of the job are on DAIC, not yet in git. | Closed |
| O10 | 1000-episode policy comparison, BlueSky against the port. **Decided (D36). Not started.** Note of Claude, corrected after judge finding J4-5: the SAC model file dates from 2024-07-26 and was trained on another environment. (1) Observation keys have other names (changed in 23bd655). (2) Intruder position: distance and bearing were swapped until d691a9f (2025-02-05), so the trained `x_r`, `y_r` are not a north / east position; the earlier note was wrong here. (3) The velocity frame changed in 4817f37. (4) Speed action: then TAS + action × 20 m/s, now CAS + action × 20 kt. (5) Start speed: then 150 m/s, now 100 m/s. (6) Geometry: then the approach came from the north, now from the east. An adapter for (1) to (3) lets the model run, but not at its trained behaviour. **Decided (D36, updated): a new SAC model trained in BlueSky Gym on the present environment, just before release; the user starts the training.** | Work before release |
| O11 | Limit of `obs_x_r` in merge (J4-1). **Closed: five limits changed (D37).** | Closed |
| O12 | Unit tests of `MergeRouteChecks` with known errors (J4-2). **Closed: the 8 helper mutations of the judge are caught (`results/p4_helper_mutations.json`).** The tests are in `tests/test_merge.py`; `test_gym_tasks.py` now demands the 7 route fields by name. | Closed |
| O13 | Very small heading commands (J4-3). **Closed: named in the README (D38).** | Closed |
| O14 | Text corrections (J4-4, J4-7, J4-8). **Closed.** | Closed |
| O15 | Flight tests on a CPU with AVX-512: 9 of 46 episodes exceeded the laptop limits there (job 333704), because the generated scenario differs by 1 ulp. The tests now start from the recorded scenario (D39). **Closed: job 347839 (25ed8c4, node gpu54, `AVX-512: True`), 454 passed, 0 failed (section 4).** First run (job 334300, 2026-12-28): the scenario failures are gone, 2 speed conversion tests fail (section 4). Fix, approved by the user on 2026-12-28: `test_speed_conversions` gives a JAX array, as the simulator does; the limit stays 0 and `src` does not change. Imitation on the laptop (`arcsin` of the generator + 1 ulp, 57 tests): the old tests give 10 failures, the new ones 0. | Closed |
| O16 | Two rule sets (user, 2026-12-30): one tagged legacy (the flights of BlueSky), one with corrected scenarios, wind and fuel. **Not started, plan not written.** Found by Claude in BlueSky 1.1.1 (short runs, 2026-12-30). Wind: (1) `Windfield.remove` writes the latitudes into `lon`; (2) `getdata` with a scalar `np.float64` altitude gives the wind at 0 m, so `creconfs` uses a wrong wind; (3) `addpointvne` with grid points in longitude-first order gives wrong values without an error (30 in place of 40); (4) wind 0 just outside a grid. The wind triangle itself agrees for a constant wind (one case). Fuel (OpenAP in BlueSky): thrust = drag + mass × acceleration, with no climb term (climb of 12 m/s: 38.1 kN, the missing term is 39.9 kN); the fuel flow can be negative (-0.223 kg/s); the mass does not decrease. Recommendation: fixed version names, not "newest", because the meaning of "newest" moves. | User: name and scope, after P5 |
| O17 | Plain JAX exception above 35,000 ft in P5a. **Closed: accepted (D42).** | Closed |
| O18 | Limits under `jit` in P5a. **Closed: approved (D43).** | Closed |
| O19 | Interactive browser viewer. **Decided (D44, D53): step P6b, after P7. Not started, plan not written.** Example: huggingface.co/spaces/somnathab3/atc-scenario-studio (a replay of a BlueSky run). | Plan: after P7 |
| O20 | Limits under `jit` of descent and vertical_cr (`FLIGHT_LIMIT`, `STEP_LIMIT` in `tests/test_vertical_tasks.py`). **Closed: approved (D50).** R2 on 104 episodes; values and episodes in `results/p5b_limits.txt`. | Closed |
| O21 | Plain JAX exception of vertical_cr: longitude, limit 2e-14 deg (`PLAIN_FLIGHT_LIMIT`). **Closed: approved (D49).** 9 of 52 episodes, one intruder each, never the agent, largest 1.7e-15 deg. Cause measured: at the first different update the sine (seed 2) or the cosine (seeds 101, 103, 108, 112) of JAX differs from NumPy by 1 ulp and moves the longitude; in the other 43 episodes no such value moves it. The same property as horizontal_cr seed 33. | Closed |
| O22 | (1) P5 on a GPU and on a CPU with AVX-512: **at the end of the port (D51), required before release.** Prompt: `scratch/p5/daic_p5b_prompt.md`. (2) An independent judge of the P5a and P5b code: **open.** Prompt: `scratch/p5/judge_p5b_prompt.md`. | User starts them |

## 7. Not checked (state of 2026-12-27)

- D14 on the node cor1, where the scenario test failed before D14. The tests with D14 and D15 pass on
  a GPU (job 333704, node gpu55) and on a CPU with AVX-512 (job 347839, node gpu54).
- On a CPU with AVX-512: the 65 slow tests and the 10 tests that need stable-baselines3. The other
  tests of commit 25ed8c4 pass there (O15, job 347839).
- float32 for the new tasks. The density mode "uniform" of sector_cr. sector_cr multi agent with
  another agent count than 10. Rendering. Speed. A model trained in BlueSky Gym, run in the port (G4).
- A multi-agent record with a low relative speed (the recorder has no turn policy for it).
- The 65 tests marked `slow` are not in the default run (they passed on the laptop on 2026-12-28).
- Which sine routine JAX uses on a CPU.
- P4 merge: CAS 163 (not reachable at this altitude), float32, rendering (P7), ids (P6) and speed (P8).
  A natural runway end exactly at decision 50 is checked: seed 310 `zero` and seed 202 `goal`, not in git.
- P4 merge on the GPU: plain JAX after update 300, and the plain JAX decisions.
- P5a and P5b: the GPU, a CPU with AVX-512, an independent judge (O22). A vertical speed that is not a number: BlueSky sets it
  to 0, the port does not copy that.
- P5b: float32, rendering (P7), the ids (P6), a natural end exactly at decision 300 (a synthetic test covers the
  step limit; each recorded episode ends before decision 100), a second `reset` of the reference descent without
  an episode end (decision A: another behaviour by choice).
- Merge does not model the unused vertical-autopilot outputs `ap_vs` and `tgt_vs`. Actual `alt`, `vs`, `selalt`,
  `selvs` and VNAV-off are checked in the merge replay.
- Static CR phase validation accepts a Python scalar altitude only. Array altitudes raise
  `ValueError`; a changing altitude is `kinematics.substep_vertical`.

## 8. Scope of the final check

A final check must test G1 to G6 on the released code, on a machine other than the laptop:

1. Each environment against new BlueSky recordings (new seeds, each policy, each way an episode
   ends), CPU and GPU, with the rules R1 to R5. For merge, keep the C1 exclusion of two resets
   with no update and name it in the comparison.
2. The API: the calls, ids, spaces and keys of BlueSky Gym, by running the same user script on both.
3. A model trained in BlueSky Gym, evaluated in both simulators (G4).
4. The speed claim, each simulator in its own process, compile time apart (G5).
5. Mutations of the port code and of the test helpers: each one must make a test fail.
6. Each row of sections 3 and 6 of this file: is the decision still right on the final code?
