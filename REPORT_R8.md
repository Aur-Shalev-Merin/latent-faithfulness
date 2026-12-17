# REPORT_R8: without the curriculum, thoughts are used where they are needed; a hop mixture without stages gives a little unneeded use

Preregistration: `PREREG_R8.md` (commit `8967858`), pushed to GitHub before the first R8 run.
Analysis: `src/analyze_r8.py`, which implements the preregistered rules and writes
`results_r8/analysis_r8.json`. Every verdict below comes from that file.

`src/describe_r8.py` was written after the grid finished and after the analysis had been run. It adds
tables and writes `results_r8/descriptive_r8.json`. No verdict depends on it. Numbers the prereg does not
list are marked **post hoc**.

## Short version

- **H8a: without the curriculum, thoughts are used where they are needed. Supported, but on a knife
  edge.**
  - No-thought models trained without the curriculum (KB) leave two of the three cells unsolved:
    L2 k\*=4 clearly (mean accuracy 0.925) and L2 k\*=3 barely (0.98996, which is 0.00004 below the
    0.99 boundary, about 2 answers in 48,000). L3 k\*=4 is nearly solved (0.997).
  - All 24 thought models in the two unsolved cells converged and all 24 use a thought: 24/24 = 1.00
    [0.86, 1.00].
  - If L2 k\*=3 had fallen on the other side of the boundary, H8a would have had 12 evaluable runs, below
    the preregistered minimum of 20, and would have been **not evaluable**. The 12 runs of L2 k\*=4
    would still all use a thought.
  - Across all three cells, no K model bypasses its thoughts: 33 use, 3 in between (all in L3 k\*=4,
    the cell closest to solved).
- **S8: thought models learn these settings without the curriculum. Learned.**
  - 36 of 36 converged, all at accuracy 1.000, after a median of 1,000 steps (750–3,750). With the
    curriculum, R5 arm E's thought models took a median of 1,250.
  - The no-thought models trained the same way did not: in L2 k\*=4 none reached 0.95 in 20,000 steps.
- **H8b: a hop mixture from step 0, without stages, gives a little unneeded use. Partial.**
  - 5 of 36 use a thought (M): 0.14 [0.06, 0.29]. More than without the curriculum (R7 arm I: 0/36;
    discordant 5 vs 0; exact one-sided McNemar p = 0.031), far fewer than with it (R4: 20/36; discordant
    0 vs 15).
  - Every M user is an R4 user. So the mixture keeps use in a quarter of the seeds that use a thought
    with the curriculum, and creates it in none that do not.
- **Taken together with R7:** without the curriculum, in the six settings tested, use followed need.
  Where no-thought models solve the task, 0 of 36 thought models use a thought (R7 arm I). Where they do
  not, 33 of 36 do, and none bypasses (R8 arm K). The two groups of cells also differ in depth (L2–L3
  against L4–L6), so this round does not separate need from depth.

| without the curriculum | no-thought mean accuracy (b) | use | in between | bypass |
|---|---|---|---|---|
| L2 k\*=4 (K) | 0.925, unsolved | 12 | 0 | 0 |
| L2 k\*=3 (K) | 0.98996, unsolved (by 0.00004) | 12 | 0 | 0 |
| L3 k\*=4 (K) | 0.997, nearly solved | 9 | 3 | 0 |
| L4 k\*=3, L6 k\*=3, L6 k\*=4 (R7 I) | 1.000, 1.000, 0.99996, solved | 0 | 0 | 36 |

| the same 36 seeds (L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411) | use a thought |
|---|---|
| every batch at k\* from step 0 (R7 I) | 0 / 36 |
| k drawn from 1..k\* from step 0, no stages (R8 M) | **5 / 36** |
| hop curriculum, one stage at a time (R4) | 20 / 36 |

## Verdicts

| test | rule | result | verdict |
|---|---|---|---|
| H8a (primary) | ≥ 20 converged K runs in cells KB leaves unsolved; supported at a share ≥ 0.90; falsified below 0.70 | unsolved: L2 k\*=3, L2 k\*=4; 24 evaluable; 24 use = 1.00 [0.86, 1.00]; none excluded | **supported** |
| S8 (secondary) | ≥ 30 K runs; learned at a converged share ≥ 0.80; not learned below 0.50 | 36/36 = 1.00 [0.90, 1.00]; 12/12 in each cell | **learned** |
| H8b (secondary) | ≥ 30 seeds with M, R4 and R7 I all converged; mixture enough if share(M) ≥ 0.30 and McNemar p < 0.05 against I; stages needed if share(M) < 0.10 | 36 evaluable; M 5/36 = 0.14 [0.06, 0.29]; I 0/36; discordant 5 vs 0; p = 0.031 | **partial** |

Reported without a decision rule (prereg): M against R4, 5 against 20 users; discordant 0 (M only) vs 15
(R4 only); one-sided p (more users in M) = 1.0.

## Checks

- 108 of 108 jobs finished, with no failure and no rerun: 36 K, 36 KB, 36 M. Compute: 10.8 CPU-hours,
  2.7 hours on 4 workers (the prereg estimated about 12 CPU-hours likely, 28 at worst).
- Identity patch bitwise exact in 72 of 72 thought runs.
- Every K and KB run had a single stage with every batch at k\* (`fixed`); every M run had a single
  stage with k drawn from 1..k\* (`mix`). The block and the mixed phase were off in every run.
- Test suite: 125 passed before the grid (`results_r8/tests_pre_run.log`) and after it
  (`results_r8/tests_post_run.log`).
- Deviations: none in the runs or in the decision rules.
  - The prereg lists "steps to criterion of K, KB and M, next to the curriculum length of R5 arm E and
    R4". `analyze_r8.py` computes R5 arm E's; R4's (median 1,250, range 750–2,500, on these seeds) is
    taken from REPORT_R7, where it was marked post hoc.
  - `src/describe_r8.py` was written after the primary analysis had been run.

## H8a and S8 in detail

**Need without the curriculum (KB, 12 runs per cell)**, next to R5 arm E's no-thought models (with the
curriculum, seeds 600–609):

| cell | KB mean (range) | KB reached 0.95 | KB steps to criterion | R5 E no thought, mean | class (KB) |
|---|---|---|---|---|---|
| L2 k\*=3 | 0.98996 (0.982–0.994) | 12/12 | 6,000–8,250 | 0.863 | unsolved |
| L2 k\*=4 | 0.925 (0.913–0.946) | 0/12 | cap (20,000) | 0.745 | unsolved |
| L3 k\*=4 | 0.997 (0.9925–0.999) | 12/12 | 2,500–4,250 | 0.954 | nearly solved |

- **L2 k\*=3 sits on the boundary.** Its mean is below 0.99 by 0.0000417. That is about 2 of the 48,000
  test answers (12 runs × 4,000). The preregistered rule classes it as unsolved, and H8a's verdict
  rests on that. Read the H8a result as: in the one clearly unsolved cell, 12/12 use; in the borderline
  cell, 12/12 use.
- **No-thought models do better without the curriculum.** On every one of the 30 seeds shared with
  R5 arm E, the no-thought model trained without the curriculum is more accurate than the one trained
  with it (by 0.067–0.198 in L2 k\*=3, 0.133–0.261 in L2 k\*=4, 0.008–0.195 in L3 k\*=4; **post hoc**).
  So how much a setting "needs" thoughts, measured this way, depends on how the no-thought model was
  trained. The cells are needier under the curriculum than without it.

**Thought models without the curriculum (K)** by cell:

| cell | converged | use | in between | bypass |
|---|---|---|---|---|
| L2 k\*=3 | 12/12 | 12 | 0 | 0 |
| L2 k\*=4 | 12/12 | 12 | 0 | 0 |
| L3 k\*=4 | 12/12 | 9 | 3 | 0 |

- Every K run reached accuracy 1.000 at k\*.
- Users' swap scores: 0.973–1.000. Users' largest mean-ablation drop: 0.61–0.77.
- **The three in-between runs** are L3 k\*=4 seeds 603, 605 and 609, with swap scores 0.36, 0.40 and 0.57
  and largest mean-ablation drops 0.32–0.48. Their no-thought counterparts reach 0.997–0.998. With the
  curriculum (R5 arm E), all three used a thought (swap score 1.0).
- **Against R5 arm E on the same 30 seeds** (same initialisation and data, with the curriculum): 27 use
  in both; 3 in between without the curriculum and use with it (the three above). No seed uses a thought
  without the curriculum and not with it.

## H8b in detail

Use by cell, on the same seeds:

| cell | R7 I, no curriculum | R8 M, hop mixture | R4, curriculum |
|---|---|---|---|
| L4 k\*=3 | 0/12 | 1/12 | 6/12 |
| L6 k\*=3 | 0/12 | 0/12 | 6/12 |
| L6 k\*=4 | 0/12 | 4/12 | 8/12 |
| total | 0/36 | 5/36 | 20/36 |

- **The five M users:** L4 k\*=3 seed 411; L6 k\*=4 seeds 400, 403, 410 and 411. All five use a thought
  in R4 and bypass in R7 I. Swap scores 0.79–1.00; largest mean-ablation drop 0.29–0.75.
- **M against R4, status by status:** 15 bypass in both; 5 use in both; 14 R4 users bypass in M; 1 R4
  user is in between in M (L6 k\*=3 seed 410, swap score 0.51); R4's one in-between run bypasses in M.
  No R4 bypasser uses a thought in M.
- **M's bypassers** bypass fully: 29 of 30 have a swap score below 0.1 (median 0.000; largest 0.107).
- Every M run converged (accuracy ≥ 0.999).

## Descriptive (listed in the prereg)

**Steps to criterion** (accuracy 0.95 at k\*, checked every 250 steps; each followed by the 3,000 extra
steps):

| arm | median (range) | reached |
|---|---|---|
| K (thought, no curriculum, L2–L3) | 1,000 (750–3,750) | 36/36 |
| KB (no thought, no curriculum, L2–L3) | 7,250 (2,500–20,000) | 24/36 |
| R5 E thought models, with the curriculum, same cells | 1,250 | 30/30 |
| M (thought, hop mixture, L4–L6) | 750 (500–3,750) | 36/36 |
| R7 I (thought, every batch at k\*, L4–L6) | 500 (500–1,500) | 36/36 |
| R4 thought models, with the curriculum, same seeds | 1,250 (750–2,500) | 36/36 |

**Over training** (the ISR log every 250 steps of the main phase, 500 pairs):

- **K:** every run's status at its first converged log point matched its status at the end: use at
  both in 33 runs; in between at both in 1. The other 2 (in between at the end) never logged an accuracy
  of 0.95 (the log uses its own 500 samples, not the criterion check's). Users' first logged
  step with a swap score above 0.7: 750 in 17, 1,000 in 7, and 1,250–3,750 in the other 9.
- **M:** status at the first converged log point matched the end in every run that had one (28 bypass,
  5 use; 3 never logged an accuracy of 0.95). At 500 steps, 14 runs had converged and none used
  a thought. The users reached the criterion later than most bypassers: at 750 (1) and 1,000 steps (4),
  against 500 for 15 of the 30 bypassers (**post hoc**). No M bypasser had a swap
  score above 0.022 at any log point at which it was converged (**post hoc**).

**Users' readouts.** The cross-function readout of the most-used thought (j\*, m̂):

- K: j1 m1 in 25; j2 m1 in 4; j3 m2 in 2; j1 m0 in 1; j1 m2 in 1.
- M: j1 m1 in 2; j4 m2 in 2; j3 m1 in 1.

Readout of every thought (**post hoc**): 28 of the 33 K users hold the one-hop node in thought 1, and in
most the later thoughts hold one more hop each (k\*=3: 1, 2, – in 9; k\*=4: 1, 2, 3, – in 10). R5 arm E's
users, with the curriculum, hold it in thought 1 in 14 of 30. Two K users hold x in thought 1.

**Attention from the answer position to x** (largest per-head mean over layers, median):

| arm, status | n | median |
|---|---|---|
| K, use | 33 | 0.078 |
| K, in between | 3 | 0.948 |
| M, use | 5 | 0.090 |
| M, in between | 1 | 0.610 |
| M, bypass | 30 | 0.948 |

## What R8 says (interpretation)

- **Without the curriculum, use followed need in all six settings tested.** R7 showed that thought
  models trained without the curriculum never use their thoughts where a no-thought model solves the
  task. R8 shows that they almost always do where it does not, and that they learn those settings
  quickly (1,000 steps), while the no-thought models need 7 times longer or never get there. Need was
  measured the same way in both rounds, with no-thought models trained without the curriculum.
- **So R4's falsification of the necessity hypothesis is a property of curriculum training.** The
  curriculum does not change use where thoughts are needed (27 of 30 seeds use with and without it; the 3
  others are in between without it). It adds use where they are not needed (20/36 against 0/36).
- **Most of that added use needs the stages.** Seeing one- and two-hop examples from the start gives
  5 of 36, a quarter of the curriculum's 20, and only in seeds that use a thought under the curriculum
  too. Learning one hop before two, and two before three, accounts for the rest. One reading, not tested
  here: under stages, a model first solves one hop directly, then extends that working computation
  through a thought when a second hop is added. Without stages, the hops are learned together and a
  single direct computation wins in settings where one fits.
- **What this does to the story.** The paper's argument was "training history decides use". After R8
  it splits in two:
  - without the curriculum, in these settings, use followed need;
  - in settings that do not need thoughts, training history decides whether they are used anyway: the
    curriculum adds use (R4 against R7 I and R8 M); a thought route learned first keeps it (R6, R7 JT2);
    a direct route learned first keeps it away (R5 arm D, R7 JD2).
  - The first-route experiments were all run in settings that do not need thoughts. Whether a direct
    route learned first would keep use away where thoughts are needed is not tested.

**Limits:**

- **Need and depth are confounded.** The cells that need thoughts are shallow (L2 and L3); those that do
  not are deep (L4 and L6). R7 and R8 cannot say whether thought models without the curriculum use their
  thoughts because they need them or because they are shallow. A test at fixed depth, varying k\* so
  that the same L is solved at one k\* and unsolved at another, would separate them.
- **The H8a verdict rests on a borderline cell.** L2 k\*=3's class was decided by 0.00004 of accuracy.
  In that cell a no-thought model gets 99% of answers right, so its "need" is small. All 12 thought
  models there use their thoughts anyway.
- **Need depends on training.** No-thought models are better without the curriculum in every seed
  tested. Need measured with curriculum-trained no-thought models (as in R4 and R5) overstates it in
  these cells.
- **M differs from R4 in more than the order of the stages.** M also reaches the criterion sooner
  (median 750 steps against 1,250), and none of its batches is limited to fewer than k\* hops. R8 cannot
  say whether the order or the time spent on fewer hops before the full task matters.
- **Small numbers in M.** Five users; the McNemar test against R7 I rests on 5 discordant seeds
  (p = 0.031).
- The design was proposed by the AI assistant after R7 and approved by the author. Every threshold was
  written knowing R4, R5 arm E and R7.

## Files

- `PREREG_R8.md`: the preregistration.
- `src/grid_r8.py`, `src/analyze_r8.py`: the grid and the preregistered analysis.
- `src/describe_r8.py`: descriptive and post hoc tables.
- `results_r8/analysis_r8.json`, `results_r8/descriptive_r8.json`: outputs.
- `results_r8/{K,KB,M}`: per-run records and logs (models are not committed).
- `results_r8/grid_stdout.log`, `results_r8/grid_progress.log`: grid logs.
- `results_r8/tests_pre_run.log`, `results_r8/tests_post_run.log`: test suite before and after the grid.
