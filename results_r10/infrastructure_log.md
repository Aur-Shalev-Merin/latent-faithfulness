# Round 10: infrastructure events

- **2026-12-19, about 17:12 UTC.** The session's worker process was restarted, which killed the grid
  (`src/grid_r10.py`) and the four jobs in progress: ID L6 k\*=3, seeds 408, 409, 410 and 411. 108 of 188
  runs had finished (their records are unaffected; a record is written atomically only when a run ends).
  The four interrupted jobs had written no record; their partial logs are kept in
  `results_r10/ID/logs_interrupted/`. The grid was restarted with the identical command
  (`python src/grid_r10.py --workers 4 --root results_r10`), which skips finished runs and reruns the four
  interrupted jobs from the start with their identical commands (PREREG_R10.md, Section 8). Nothing
  about any run's result was looked at before the restart.
