# REPORT_R10: Coconut's curriculum also creates unneeded use, but less than the hop curriculum

Preregistration: `PREREG_R10.md` (commit `9ae7e53`), pushed to GitHub before the first R10 run. The author
authorized committing, pushing and running the round without reviewing the preregistration first.
Analysis: `src/analyze_r10.py`, which implements the preregistered rules and writes
`results_r10/analysis_r10.json`. Every verdict below comes from that file.

`src/describe_r10.py` was written after the grid finished and after the analysis had been run. It adds
tables and writes `results_r10/descriptive_r10.json`. No verdict depends on it. Numbers the prereg does
not list are marked **post hoc**.

## Short version

- **H10a (primary): Coconut's curriculum creates use where thoughts are not needed. Partial.**
  - In L4 k\*=3, L6 k\*=3 and L6 k\*=4 (no-thought models solve all three), 9 of 36 thought models trained
    with Coconut's curriculum (C) use a thought: 0.25 [0.14, 0.41]. The same 36 seeds trained at k\* from
    the start without any curriculum (R7 arm I): 0 of 36. Exact one-sided McNemar, 9 seeds against none,
    p = 0.002.
  - The rule needed a share of at least 0.30 and p < 0.05 for "creates use", and below 0.10 for "does not".
    0.25 falls in between: two seeds short of 0.30.
- **H10b: under Coconut's curriculum, a start from a solving no-thought model blocks use. Not evaluable.**
  The rule required at least 30% users in C. Reported anyway: from that start (CD), 4 of 36 use a thought
  (0.11 [0.04, 0.25]); 8 seeds use one only from scratch, 3 only from the solving start (p = 0.11).
- **H10c: the same as H10a in R9's four settings. Creates use.** 41 of 80 (0.51 [0.40, 0.62]) use a
  thought with Coconut's curriculum (C9), against 9 of the same 80 seeds without a curriculum (R9 arm N);
  34 seeds use one only with it, 2 only without it (p = 1 × 10⁻⁸). In L2 k\*=2, 18 of 20 against 3.
- **S10: thought models learn the task under Coconut's curriculum. Learned.** 152 of 152 converged
  (accuracy 0.99875–1.000). Every stage of every run was mastered, in a median of 250 steps.
- **So staged training in general, not only adding hops, creates use that need does not explain, but adding
  hops creates more.** Over the same 116 seeds in the seven solved settings (post hoc): 50 use a thought
  with Coconut's curriculum, 77 with the hop curriculum (R4) and 9 with no curriculum (R7 arm I, R9 arm N).
- **The 2 × 2** (descriptive), same 36 seeds: Coconut's curriculum from random initialisation 9 users, from
  the solving no-thought model 4; no curriculum from random initialisation 0 (R7 arm I), from the solving
  no-thought model 0 (ID). The curriculum matters more than the start here; the start's effect is in the
  direction of R5 and R7 (fewer users from the solving start) but is not significant.

## Verdicts

| question | result | verdict |
|---|---|---|
| H10a (primary): does Coconut's curriculum create use where thoughts are not needed? | 9/36 [0.14, 0.41]; no curriculum 0/36; p = 0.002 | partial |
| H10b: does a start from a solving no-thought model block it? | C 9/36 is below the 30% needed; CD 4/36 [0.04, 0.25], p = 0.11 | not evaluable |
| H10c: the same in R9's settings? | 41/80 [0.40, 0.62]; no curriculum 9/80; p = 1 × 10⁻⁸ | creates use |
| S10: does the task get learned? | 152/152 converged [0.975, 1.00] | learned |

Every question met its preregistered minimum sample size except H10b, whose condition on C's share was not
met.

## Checks

- All 188 jobs finished (C 36, CD 36, C9 80, ID 36); none failed.
- Identity patch bitwise equal in 188 of 188 runs.
- Every Coconut run had the Coconut flag on and nothing it does not support; its stages ran in order
  0, 1, …, k\* and reached the final stage (152/152). Every ID run trained in a single stage at k\*
  without Coconut's flag. Only CD and ID started from a saved model.
- Test suite: 163 passed before the first run (`results_r10/tests_pre_run.log`) and after the grid
  (`results_r10/tests_post_run.log`).
- **Infrastructure event (logged in `results_r10/infrastructure_log.md`):** the session's worker process
  restarted at about 17:12 UTC, after 108 of 188 runs, and killed the grid and the four jobs in progress
  (ID L6 k\*=3, seeds 408–411), which had written no record. The grid was restarted with the identical
  command; the four jobs reran from the start (prereg, Section 8), and their partial logs are kept in
  `results_r10/ID/logs_interrupted/`. No result had been looked at.

## H10a, H10b and H10c in detail

### H10a: Coconut's curriculum against no curriculum (R7 arm I), same seeds

| cell | C use | C bypass | C middle | R7 arm I use | R4 (hop curriculum) use |
|---|---|---|---|---|---|
| L4 k\*=3 | 3 | 8 | 1 | 0 | 6 |
| L6 k\*=3 | 1 | 10 | 1 | 0 | 6 |
| L6 k\*=4 | 5 | 7 | 0 | 0 | 8 |
| all | 9 | 25 | 2 | 0 | 20 |

- 9 users, 0.25 [0.14, 0.41]; 9 seeds use a thought only with Coconut's curriculum, none only without it
  (p = 0.0020). Short of the 0.30 needed for "creates use"; above the 0.10 below which it would not. **Partial.**
- Descriptive: against the hop curriculum (R4) on the same seeds, 9 against 20. Every C user also uses a
  thought with the hop curriculum; 11 seeds use one only with the hop curriculum (p = 0.0005 for more users
  with it). Against R8's hop mixture without stages (arm M, 5/36): 5 seeds only with Coconut's curriculum,
  1 only with the mixture (p = 0.11).

### H10b: from the solving no-thought model (CD)

- Not evaluable: the rule needs at least 30% users in C among the paired seeds, and C has 25%.
- Reported: 4 of 36 CD runs use a thought (L4 k\*=3: 2; L6 k\*=4: 2), 32 bypass. Against C on the same
  seeds, 8 use one only from scratch, 3 only from the solving start, 1 in both (p = 0.11).
- Descriptive: against the hop curriculum from the same start (R5 arm D, 2/36), 4 against 2 (p = 0.34);
  against the released direct-first route of R7 (arm JD2, 2/36), 4 against 2.

### H10c: R9's settings, against R9 arm N (no curriculum), same seeds

| cell | C9 use | C9 middle | C9 bypass | R9 arm N use | R4 use |
|---|---|---|---|---|---|
| L2 k\*=2 | 18 | 1 | 1 | 3 | 20 |
| L3 k\*=3 | 9 | 5 | 6 | 1 | 15 |
| L4 k\*=4 | 7 | 4 | 9 | 4 | 12 |
| L5 k\*=4 | 7 | 2 | 11 | 1 | 10 |
| all | 41 | 12 | 27 | 9 | 57 |

- 41 users, 0.51 [0.40, 0.62]; 34 seeds only with Coconut's curriculum, 2 only without (p = 9.7 × 10⁻⁹).
  **Creates use.**
- Descriptive: against the hop curriculum (R4), 41 against 57; 10 seeds use a thought only with Coconut's
  curriculum, 26 only with the hop curriculum (p = 0.006 for more with the hop curriculum).

### S10

152 of 152 Coconut runs converged (C 36/36, CD 36/36, C9 80/80), at accuracies of 0.99875–1.000. ID: 36/36.

## Descriptive (listed in the prereg)

- **The 2 × 2** (36 seeds, all four converged): Coconut's curriculum from random initialisation 9 users;
  from the solving no-thought model 4; no curriculum from random initialisation 0 (R7 arm I); no
  curriculum from the solving model 0 (ID). CD against ID: 4 seeds against none (p = 0.0625). ID against
  R7 arm I: no users in either.
- **Pooled, the same 116 seeds in seven solved settings** (C and C9 against R7 arm I and R9 arm N, and
  against R4): Coconut's curriculum 50 users, no curriculum 9 (43 seeds only with Coconut's curriculum, 2
  only without; p = 3 × 10⁻¹¹), hop curriculum 77 (37 only with the hop curriculum, 10 only with Coconut's;
  p = 5 × 10⁻⁵ for more with the hop curriculum).
- **Over the stages.** Every stage of every run reached 0.95 (generated answers), in a median of 250 steps
  (one check); the curriculum ended after a median of 1,250 steps (C and C9; CD 1,000), at most 2,000.
  Written chain of thought at stage 0 had a median accuracy of 1.000. Users at the end of each stage
  (stage-end swap test):

  | arm | stage 1 | stage 2 | stage 3 | stage 4 (k\*=4 cells only) |
  |---|---|---|---|---|
  | C | 3/36 | 5/36 | 8/36 | 5/12 |
  | CD | 0/36 | 0/36 | 4/36 | 2/12 |
  | C9 | 12/80 | 25/80 | 22/60 | 15/40 |

  First stage with use, for runs that end as users: C at stage 1 in 3, stage 2 in 2, stage 3 in 3, stage 4
  in 1; CD all 4 at stage 3; C9 at stages 1, 2 and 3 in 12, 13 and 14, stage 4 in 1, and 1 user never used a
  thought at a stage end.
- **End of the curriculum against the end of training:** unchanged in every C and CD run (9 use, 25 or 32
  bypass, 2 middle). In C9, 40 of 41 final users already used a thought at the end of the curriculum; 1
  moved from middle to use, 1 from use to middle, 1 from bypass to middle.
- **ID:** reached 0.95 at k\* at its first or second check (median 250 steps); all 36 bypassed from the
  first converged measurement to the end.
- **Warm starts (CD and ID):** the R4 no-thought models answer correctly without thoughts (median 1.000)
  and, before any training, poorly with k\* thoughts in the input (median 0.37).
- **Users' readouts** (cross-function readout of the most-used thought, j\*, and the hop it holds, m̂):
  - C: j\*=1 with m̂=1 in 4, m̂=2 in 2; j\*=2, m̂=2 in 1; j\*=3, m̂=3 in 1 and m̂=2 in 1. The thought holds
    the hop it replaced (m̂ = j\*) in 6 of 9.
  - C9: m̂ = j\* in 33 of 41 (j\*=1: 24; j\*=2: 4; j\*=3: 5). The other 8: j\*=1 with m̂=2 in 5 and m̂=3
    in 1; j\*=3 with m̂=2 in 1; 1 without a readout.
  - CD: m̂ = j\* in 2 of 4.
- **Attention from EOT to x** (most attentive head, median): C users 0.35, bypassers 0.995; C9 users 0.12,
  bypassers 0.99; CD users 0.99 and bypassers 0.999; ID 0.995.

## Post hoc

- **Every user, with the same seed under the other curricula** (`descriptive_r10.json`, "users"):
  - all 9 C users use a thought under the hop curriculum (R4) and bypass without a curriculum (R7 arm I);
  - of the 41 C9 users, 31 use a thought under the hop curriculum, 9 bypass and 1 is in between; 34 bypass
    without a curriculum (R9 arm N) and 7 use one;
  - of the 4 CD users, 2 bypass under the hop curriculum (R4) and all 4 bypass without a curriculum. The CD
    users attend from EOT almost only to x (0.94–0.995) and still use a thought (swap scores 0.83–1.00;
    mean-ablating their most-used thought costs 0.61–0.72 accuracy).
- **Less all-or-nothing.** On the same 116 seeds, 14 Coconut runs fall in the middle band (C 2: swap scores
  0.31 and 0.59; C9 12: 0.31–0.67), against 3 with the hop curriculum (R4) and none without a curriculum
  (R7 arm I, R9 arm N). CD has none.
- **Ablation agrees with the swap test:** mean-ablating the most-used thought costs users a median of 0.71
  (C), 0.66 (CD) and 0.70 (C9) accuracy, and bypassers a median of 0.00–0.02 (largest 0.27).
- **By shape (exploratory):** with Coconut's curriculum, 34 of 60 runs use a thought in settings with as
  many layers as hops, 16 of 56 in settings with more layers than hops.
- **Compute:** 28.0 CPU-hours (C 6.6, CD 6.3, C9 9.8, ID 5.3), on 4 workers: 5.15 hours before the restart
  and 1.92 after it.

## What R10 says (interpretation)

- **Staged training in general creates unneeded use, not only adding hops.** Coconut's curriculum never
  shows the model fewer hops: every example has k\* hops, and stages only move written steps into
  thoughts. It still raises use where thoughts are not needed well above no curriculum (pooled 50 of 116
  against 9), in both groups of settings. The primary test fell two seeds short of its threshold (9 of 36
  against 0.30 × 36 = 10.8), so its verdict is partial; the secondary test in R9's settings, with more
  seeds, clears it easily.
- **Adding hops creates more.** On the same seeds, the hop curriculum gives 77 of 116 users, Coconut's 50.
  In the deeper settings of R7, every Coconut user is also a hop-curriculum user, so the seeds that
  Coconut's curriculum pushes to use thoughts are a subset of those the hop curriculum pushes.
- **Use forms during the curriculum, at any stage, and is then kept.** Unlike the hop curriculum, after
  whose first stage every model bypassed (R5), Coconut's first stage already produces users (C 3 of 36,
  C9 12 of 80). Status at the end of the curriculum predicts the final status in 149 of 152 runs, with no
  change through the 3,000 extra steps in C and CD.
- **When a thought is used, it usually holds the hop it replaced** (m̂ = j\* in 6 of 9 C users and 33 of
  41 C9 users), as one would expect if each thought took over the written step it replaced.
- **The start still matters, but less clearly.** From a no-thought model that already solves the task,
  Coconut's curriculum gives 4 of 36 users, against 9 of 36 from scratch and 0 of 36 with no curriculum
  from the same start. The direction matches R5 and R7 (a working direct route persists), but the
  difference from scratch is not significant (p = 0.11), and H10b was not evaluable. Two of the four CD
  users bypass under the hop curriculum, so they are not simply seeds that use thoughts under any staged
  training.
- **For latent reasoners in practice:** this is still a toy task trained from scratch or from a small
  no-thought model, with one thought per step, criterion-based stages and no optimizer reset. It shows
  that Coconut's own training schedule is enough to create thoughts that matter where a matched model
  without thoughts shows they are not needed, and that a pretrained-like start reduces, but does not
  remove, that use. It does not test pretrained language models.

## Deviations and disclosures

- None of the preregistered rules, cells, seeds or thresholds changed. The restart (Checks) is the only
  deviation from an uninterrupted run, and it is the logged rerun the prereg allows.
- Disclosed in the prereg: one dry-run swap score (seed 990, L4 k\*=3, a bypass) was seen before the
  prereg was written, after the Coconut arms and their rules were fixed; the ID arm (descriptive only) was
  added afterwards.

## Files

- `PREREG_R10.md`, `REPORT_R10.md`
- `src/grid_r10.py`, `src/analyze_r10.py`, `src/describe_r10.py` (post hoc)
- `tests/test_r10.py`, `tests/test_analyze_r10.py`
- `results_r10/{C,CD,C9,ID}/runs/*.json` (per-run records), `results_r10/*/logs/`
- `results_r10/analysis_r10.json`, `results_r10/analyze_stdout.log`, `results_r10/descriptive_r10.json`
- `results_r10/grid_progress.log`, `results_r10/grid_stdout.log`, `results_r10/infrastructure_log.md`
- `results_r10/tests_pre_run.log`, `results_r10/tests_post_run.log`
- `kaggle/round10/`: a Kaggle kernel that reruns round 10 independently (not part of the preregistered run)
