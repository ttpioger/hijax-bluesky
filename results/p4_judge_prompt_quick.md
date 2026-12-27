Wait until results/p4_ready.txt exists. Then read results/p4_judge_prompt.md and review the P4 merge port in /home/symphony/PycharmProjects/hijax-bluesky.

Read the current diff and docs/DECISIONS.md, especially D27-D29 and the P4 code-judge row. Check the padding-mask regression, array-altitude ValueError, exact golden filename check, both C1 cases, and the approved proposed limits in tests/test_gym_tasks.py.

Use these evidence files:
- results/tests_laptop_cpu_2026-12-27_p4.txt
- results/p4_final_strict.txt
- results/p4_extended40_approved.json
- results/p4_extended40_limits.json and .txt
- results/p4_zero40_extended.json and results/p4_random40_extended.json
- results/p4_mutations.json

Verify that the applied limits match the approved proposal and that all 90 raw episodes pass against them. Keep the historical old-limit failures visible, including nine zero plain-JAX failures over 500 updates and the later random failures. Random seed 134 ends at 450 updates; the others have 500.

Do not edit files, use a GPU, or run training. Report numbered findings with file/line or command evidence, name what you did not check, and end with one verdict: "code ready for user review", "changes needed", or "not ready".
