# Round 11: infrastructure log

Every infrastructure event (node failure, preemption, time limit) and every resubmission with the identical
command is logged here.

- 2026-12-21: setup on an Alpine CPU compute node (the Remote Control host), not a login node. `pytest` was not in
  the environment and was installed (9.2.0) before running the tests; 55 passed (`tests_alpine.log`).
- Dry runs (jobs 38092208-38092211): all four finished on their first submission. No failure, no resume.
