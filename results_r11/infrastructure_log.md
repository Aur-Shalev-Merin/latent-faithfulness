# Round 11: infrastructure log

Every infrastructure event (node failure, preemption, time limit) and every resubmission with the identical
command is logged here.

- 2026-12-21: setup on an Alpine CPU compute node (the Remote Control host), not a login node. `pytest` was not in
  the environment and was installed (9.2.0) before running the tests; 55 passed (`tests_alpine.log`).
- Dry runs (jobs 38092208-38092211): all four finished on their first submission. No failure, no resume.
- Wave 1 (jobs 38095318 = PB, 38095319 = PC; seeds 1100-1109): all 20 runs finished on their first submission,
  2026-12-21 06:13-18:39. No failure, no resume, no out-of-memory event (micro-batch 32 throughout).
- Remote Control host changed at 14:22-14:23 (24-hour CPU job limit). Runs were unaffected; monitoring paused
  until the new host reattached the session.
