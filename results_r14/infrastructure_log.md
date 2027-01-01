# Round 14: infrastructure log

- 2026-12-30: the smoke run was first submitted with the launcher's command (job 39289515) and had not started after
  13 hours in the queue. With the author's approval the same script and arguments were submitted to the test queue
  (job 39344508: `--qos=gpu-testing --gres=gpu:a100_3g.20gb:1`, a 20 GB slice of an A100). It ended with exit 0 after
  13 min 26 s. Job 39289515 was then cancelled; it never ran.
- 2026-12-30 11:21: at the author's request the time limit of the 16 pending F tasks (job 39346137, indices 0-15) was lowered from
  8 to 4 hours with `scontrol update JobId=39346137 TimeLimit=04:00:00`, to shorten the wait in the queue. No task was
  running. Nothing else was changed. A run that hits the limit is resubmitted with the identical command for its index
  and the same 4-hour limit, and resumes from its last finished epoch.
- 2026-12-31: all 16 F tasks (job 39346137) finished on their first submission, 01:40 to 09:10. No failure, no time-out, no
  resume.
- 2026-12-31 09:11: the 12 pending O tasks (job 39538300, indices 0-3, 6-8, 10-14) got the same change at the author's request: time
  limit lowered from 8 to 4 hours with `scontrol update JobId=39538300 TimeLimit=04:00:00`. The waiting reason was
  Priority and no task was running. Nothing else was changed.
- 2027-01-01: all 12 O tasks (job 39538300) finished on their first submission, 2026-12-31 23:42 to 2027-01-01 06:47.
  No failure, no time-out, no resume.
