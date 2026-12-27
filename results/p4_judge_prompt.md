
Repositories:
- Port: /home/symphony/PycharmProjects/hijax-bluesky (current working tree, starting commit 29a7c83).
- Reference: /home/symphony/PycharmProjects/bluesky-gym, especially bluesky_gym/envs/merge_env.py and BlueSky 1.1.1.

This is the follow-up code review after the P4 code-judge verdict. The user ran the earlier tests in a copy. Read first:
- The P4 v3 plan in /home/symphony/.claude/paste-cache/2b5cfe535ec53b01.txt.
- docs/DECISIONS.md, including D19-D28, O8, G2 and the P4 code-judge row in section 4.
- The current diff, src/hijax_bluesky/tasks/merge.py, perf.py, kinematics.py, route.py,
  scripts/task_fingerprint.py, scripts/record_golden_gym.py, scripts/measure_gym_tasks.py,
  tests/gym_cases.py, tests/gym_replay.py, tests/test_gym_tasks.py and tests/test_merge.py.

Check the implementation and evidence, not just the plan:
1. Scenario generation, decision B seed inputs, raw versus wrapped waypoints, and the C1 exclusion of two resets without an update. G2 must name both main.py with TRAIN = False and an SB3 evaluation after an automatic reset.
2. The padding fix in merge.py: scenario.ac_mask[1:] must exclude padding from the intrusion count. Check tests/test_merge.py::test_padding_is_not_counted_as_intruders with 3 real aircraft and 17 padding rows.
3. Static CR phase and segment-2 thrust, with no old-task bit changes. check_phase must reject array altitudes with ValueError; check tests/test_merge.py::test_merge_static_phase_rejects_other_phases_and_bad_altitudes.
4. Merge flight, route state, actual vertical state/VNAV-off scope, observations, late flags, reward, info and end flags against the ten golden records. Check the two weighted intruder formulas in MergeRouteChecks, including frozen distance, pre-update position, route-end timing and subtraction of the last-LNAV-on position error.
5. Exact NM boundaries, all 19 real intruders, decision-50 flags, seed streams and vector-versus-single auto-reset behavior.
6. The golden file check must compare the names in tests/golden/gym_*.npz with both fixed lists, not just counts.
7. The mutation evidence in results/p4_mutations.json (17 of 17 caught) and the definitive full-suite log results/tests_laptop_cpu_2026-12-27_p4.txt: 452 passed, 65 deselected, 564.84 s.
8. The extended measurement in results/p4_zero40_extended.json and results/p4_random40_extended.json covers 40 zero seeds (0–39) and 40 random seeds (100–139), with plain and JIT flight/decision replays over all recorded updates. Random seed 134 ends naturally at 450 updates; the others have 500. The first 16 random seeds reproduce the earlier report: seeds 102, 106, 109 and 114 fail. The full random set has 21 episodes over the old limits; the zero set has nine plain-flight failures over 500 updates (12, 16, 18, 20, 23, 26, 30, 34, 35). Do not omit the later random failures.
9. Review results/p4_extended40_limits.json and .txt. They contain old limits, measured maxima, pure R2 values and no-tightening proposed limits for all 90 episodes (10 golden + 40 zero + 40 random). The user approved the proposed limits on 2026-12-27; they are applied in tests/test_gym_tasks.py (D28). results/p4_extended40_approved.json reports 0 failures against the applied limits and no applied-value mismatches. O7 is closed; wrapper seed parity (O8) remains open.
10. Use the final all-46 measurement results/gym_tasks_laptop_cpu_2026-12-27_p4.json (329 s) and results/p4_measurement_compare.json: the old-36 subset has 0 differences from P3, and the merge common parts have 0 differences. Use results/p4_final_strict.txt and results/fingerprint_p4_final.json for the final strict checks: 37,878 task arrays, 21/21 flight episodes and 23,060 wrapper arrays, all with 0 differences. Golden sizes: 10 merge files, 4,404,740 bytes; 91 golden files, 36,020,521 bytes.

You may run short read-only tests with .venv/bin/python. Do not run a full training job, do not use a GPU, and do not change any file. Report numbered findings with severity, file/line or command evidence, a list of what you did not check, and one verdict line: "code ready for user review", "changes needed", or "not ready". Distinguish measured facts from claims you did not verify. GPU, DAIC, float32, speed and rendering remain not checked; the 65 slow tests were not run as tests.
