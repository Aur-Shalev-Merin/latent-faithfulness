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
- Wave 2 (jobs 38142266 = PW, 38142267 = PN; seeds 1100-1109): all 20 runs finished on their first submission,
  2026-12-21 20:04 to 2026-12-22 12:53. No failure, no resume, no out-of-memory event. Records and logs were pushed
  by job 38142276 (afterany on both arrays) and, for 18 runs, once earlier by hand.
- All 40 final models (`*.final.pt`) are kept in /projects/$USER/r11/models; only per-run resume checkpoints are
  deleted by the code when a run finishes.

- 2026-12-22: these records and logs were copied to `main` from `r11-results` (commit `24ec54b`). The cluster
  username in file paths (the PW records' `start_state` and the PW logs) was replaced by `$USER` or `$HOME`. Nothing else
  was changed.
