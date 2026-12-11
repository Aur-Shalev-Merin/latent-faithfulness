# REPORT_R4: do latent models still use their thoughts once a no-thought model is fully trained?

Preregistration: `PREREG_R4.md` (commit `d32db31`), pushed to GitHub before any
R4 run.
Analysis: `src/analyze_r4.py`, which implements the preregistered rules.
All preregistered numbers below come from `results_r4/analysis_r4.json`. The
section marked **exploratory** was written after seeing the results, and no
decision depends on it.

## Short version

- **H4 is falsified.** In zone P, the fully trained no-thought baseline is
  essentially perfect (b ≥ 0.999). There, **73 of 180 latent runs (0.41) still
  use a thought**. The falsifier KA triggers at more than 0.20. Only 102/180
  (0.57) bypass their thoughts, and A1 needed at least 0.90.
- **The result is not borderline.**
  - Every one of the 9 zone-P cells has at least 4 of 20 runs using a thought.
  - Resampling whole cells puts the zone-P share using a thought at 0.41, with a
    95% interval of [0.28, 0.57]. The whole interval is above KA's 0.20.
  - Every preregistered robustness variant gives the same verdict.
  - In L5 k\*=3 and L6 k\*=3, all 20 no-thought baselines score exactly 1.000,
    yet 7/20 and 9/20 latent runs route their answer through a thought.
- **The fixed yardstick moved most cells:**
  - Trained to the fixed budget, the no-thought baselines reach a mean of at
    least 0.993 in all 12 cells, so zone B (b < 0.99) is empty.
  - 9 cells land in zone P. Under the old protocol, none did.
- **Thought use did not move.** Between the end of the curriculum and the end of
  the extra 3,000 steps:
  - 0 of 109 runs that used a thought stopped using it;
  - 1 of 126 runs that did not use one started (S2).

  Whether a run uses a thought rarely changes after the curriculum. (Corrected
  after outside review: runs with intermediate scores did drift toward use. See
  the second addendum.)
- **So the earlier link between baseline failure and thought use was partly a
  measurement artifact.** The cells the old protocol scored as "the no-thought
  model fails" are solved by fully trained no-thought models. The latent models
  in them use thoughts at the same rate as before.
- **Thought use is still graded across cells** (S1 holds: ρ = 0.76). But
  baseline error moves together with how deep the model is relative to the
  number of hops, so it cannot be singled out as the cause (exploratory).
  Runs that use a thought also finished the curriculum faster (S4 holds).

## Verdict

**H4: falsified.** KA is triggered, and A1 fails.

| rule | result | value |
|---|---|---|
| A1: ≥ 90% of zone-P runs bypass (ISR_any < 0.3) | **fails** | 102/180 = 0.57 [0.49, 0.64] |
| KA: > 20% of zone-P runs use a thought (ISR_any > 0.7) | **triggered** | 73/180 = 0.41 [0.34, 0.48] |
| zone N (reported): share using a thought | reported | 37/60 = 0.62 [0.49, 0.73] |
| zone N (reported): share bypassing | reported | 21/60 = 0.35 [0.24, 0.48] |
| zone B (reported) | no cell | — |

- **Brackets** are Wilson 95% intervals.
- **Zones** come from R4's own baselines at the final point, as preregistered:
  - P: b ≥ 0.999. Cells L2k2, L3k2, L4k2, L4k3, L5k2, L5k3, L6k2, L6k3, L6k4.
  - N: 0.99 ≤ b < 0.999. Cells L3k3, L4k4, L5k4.
  - B: b < 0.99. No cell.
- **Evaluability:** zone P has 180 converged runs from 9 cells. The minimum was
  40 runs from 3 cells.
- **Cluster bootstrap** (descriptive: 2,000 resamples of whole cells,
  `default_rng(21)`):
  - share using a thought: 0.41 [0.28, 0.57];
  - share bypassing: 0.57 [0.40, 0.69].
- **Zone-P cells, one by one** (out of 20 converged runs each):

  | cell | b | use a thought | bypass |
  |---|---|---|---|
  | L2 k\*=2 | 0.99985 | **20** | 0 |
  | L3 k\*=2 | 1.0000 | 4 | 16 |
  | L4 k\*=2 | 1.0000 | 4 | 15 |
  | L5 k\*=2 | 1.0000 | 6 | 14 |
  | L6 k\*=2 | 1.0000 | 5 | 14 |
  | L4 k\*=3 | 0.99984 | 7 | 11 |
  | L5 k\*=3 | 1.0000 | 7 | 12 |
  | L6 k\*=3 | 1.0000 | 9 | 11 |
  | L6 k\*=4 | 0.99964 | 11 | 9 |

  - **Runs between the thresholds:** use and bypass do not add up to 20 in 3
    cells. The missing runs have ISR_any between 0.3 and 0.7. There are 7 such
    runs in R4 overall.
  - **Removing any single cell** still leaves the zone-P share using a thought
    well above 0.20. Without L2 k\*=2, for example, it is 53/160 = 0.33.

![cells](results_r4/figures/figR4_1_cells.png)

*Figure R4-1.* Each cell appears twice:
- **Open circle:** the old protocol. The baseline is measured at the end of the
  curriculum, and so is thought use.
- **Filled circle:** the fixed budget. Both are measured after the extra 3,000
  steps.

Every arrow points left, because the baselines improve. Almost every arrow is
flat, because thought use stays where it was.

## Secondary predictions

| prediction | result | value |
|---|---|---|
| **S1:** across cells, Spearman ρ(baseline error, share using a thought) > 0, one-sided p < 0.05 | **holds** | ρ = 0.76, p = 0.002, 12 cells |
| **S2:** McNemar test, use at the snapshot vs at the final point | **no detectable change** | 0 stopped, 1 started (109 used at both points, 125 at neither); p = 1.0, 235 runs |
| **S3:** R3's snapshot cell pattern replicates, Pearson r ≥ 0.5 | **holds** | r = 0.81, 8 shared cells |
| **S4:** curriculum steps (relative to the cell median) vs snapshot ISR_any, Spearman ρ < 0, one-sided p < 0.05 | **holds** | ρ = −0.40, p = 9 × 10⁻¹⁰, 215 runs in 11 mixed cells |

- **S1.** The graded pattern from R3's exploratory analysis is there under the
  new yardstick. See the exploratory section for why it does not isolate
  baseline error.
- **S2** uses the 235 latent runs that had converged at both points. The 5
  others had not converged at the end of the curriculum; all of them converged
  by the end of the extra training.
  - **The one switch:** L4_k3_latent_s401 went from ISR_any 0.52, between the
    thresholds, to 0.96. Five more runs rose by 0.15–0.31 but stayed below 0.7
    (for example L3_k3_latent_s410, from 0.11 to 0.42). No run fell from above
    0.7 to below it.
  - **By zone:** P had 0 stops and 1 start in 179 runs; N had 0 and 0 in 56.
- **S3.** R4 under the old protocol reproduces R3's cell pattern. So the shift in
  zones comes from the new yardstick, not from a different set of runs.
- **S4.** On average, runs that used a thought finished the curriculum 140 steps
  *before* their cell's median, and runs that did not finished 204 steps
  *after* it.
  - This was a post hoc observation in R3, and it is now confirmed on new seeds.
  - It is a correlation only. It does not say whether using a thought speeds up
    learning or fast learners end up using a thought.

![switch](results_r4/figures/figR4_2_switch.png)

*Figure R4-2.* One point per latent run, with a small jitter so that runs on top
of each other stay visible. Almost every run sits in the bottom-left or top-right
corner: it either bypasses its thoughts at both measurement points or uses one at
both.

## Robustness and the old protocol

| variant | zone-P runs (cells) | share bypassing | share using a thought | verdict |
|---|---|---|---|---|
| **preregistered** | 180 (9) | 0.57 | 0.41 | **falsified** |
| zones from the cell **median** baseline | 180 (9) | 0.57 | 0.41 | falsified |
| zone P at **b ≥ 0.998** | 180 (9) | 0.57 | 0.41 | falsified |
| zone P at **b ≥ 0.9995** | 180 (9) | 0.57 | 0.41 | falsified |
| thought use at the **snapshot**, new yardstick | 179 (9) | 0.57 | 0.40 | falsified |
| **old protocol** (snapshot baselines and snapshot thought use, as in R1–R3) | 0 (0) | — | — | not evaluable |

- **The zone-P cells are the same in every variant.** Their baselines sit either
  at b = 1.000 or at 0.9996–0.99985. Zone N's cells sit between 0.9932 and
  0.9966. No threshold in the range tested moves a cell.
- **The old protocol, for comparison:**
  - no cell reaches zone P;
  - zone N: 28/100 runs use a thought (L3k2, L4k2, L5k2, L6k2, L6k3);
  - zone B: 81/135 use a thought (the other 7 cells).
  - This is the picture R1–R3 kept seeing: weaker baselines go with more thought
    use. Under the fixed budget, the zone B cells move into P and N. Their latent
    runs still use a thought about as often as before.

## The no-thought baselines

- **Every baseline gained from the extra training, or stayed the same.** The
  mean gain is +0.019, and no baseline ended lower than at its snapshot.
- **Below 0.999:** 160 of 240 baselines were below at the snapshot, and 48 of
  240 at the final point.
- **The lowest final values** are in the zone-N cells:
  - L3_k3_baseline_s411: 0.923 → 0.971;
  - L3_k3_baseline_s409: 0.951 → 0.979;
  - L4_k4_baseline_s414: 0.932 → 0.980.
- **Per-cell table:**
  - The old zone comes from the snapshot mean.
  - "Use / bypass" counts converged latent runs.

| cell | b, snapshot mean | b, final mean | b, final min | old zone → zone | converged (snapshot) | use / bypass (snapshot) | converged (final) | use / bypass (final) |
|---|---|---|---|---|---|---|---|---|
| L2k2 | 0.9638 | 0.9999 | 0.9988 | B → P | 20 | 20 / 0 | 20 | 20 / 0 |
| L3k2 | 0.9980 | 1.0000 | 1.0000 | N → P | 20 | 4 / 16 | 20 | 4 / 16 |
| L3k3 | 0.9482 | 0.9935 | 0.9710 | B → N | 19 | 15 / 4 | 20 | 15 / 4 |
| L4k2 | 0.9965 | 1.0000 | 1.0000 | N → P | 20 | 4 / 15 | 20 | 4 / 15 |
| L4k3 | 0.9886 | 0.9998 | 0.9968 | B → P | 20 | 6 / 11 | 20 | 7 / 11 |
| L4k4 | 0.9499 | 0.9932 | 0.9800 | B → N | 19 | 12 / 7 | 20 | 12 / 7 |
| L5k2 | 0.9988 | 1.0000 | 1.0000 | N → P | 20 | 6 / 14 | 20 | 6 / 14 |
| L5k3 | 0.9887 | 1.0000 | 1.0000 | B → P | 19 | 7 / 12 | 20 | 7 / 12 |
| L5k4 | 0.9603 | 0.9966 | 0.9840 | B → N | 18 | 10 / 8 | 20 | 10 / 10 |
| L6k2 | 0.9989 | 1.0000 | 1.0000 | N → P | 20 | 5 / 14 | 20 | 5 / 14 |
| L6k3 | 0.9902 | 1.0000 | 1.0000 | N → P | 20 | 9 / 11 | 20 | 9 / 11 |
| L6k4 | 0.9735 | 0.9996 | 0.9950 | B → P | 20 | 11 / 9 | 20 | 11 / 9 |

## Exploratory: what goes with thought use, if not baseline failure

Nothing here was preregistered.

- **Share of converged latent runs using a thought, by depth L and hop count
  k\*:**

  | | L = 2 | L = 3 | L = 4 | L = 5 | L = 6 |
  |---|---|---|---|---|---|
  | k\* = 2 | **20/20** | 4/20 | 4/20 | 6/20 | 5/20 |
  | k\* = 3 | — | **15/20** | 7/20 | 7/20 | 9/20 |
  | k\* = 4 | — | — | **12/20** | 10/20 | 11/20 |

- **The diagonal, L = k\* (bold), stands out:** 47/60 = 0.78 use a thought. Off
  the diagonal (L > k\*) the share is 63/180 = 0.35.
- **Off the diagonal, use rises with the number of hops:**
  - 19/80 = 0.24 at k\* = 2;
  - 23/60 = 0.38 at k\* = 3;
  - 21/40 = 0.53 at k\* = 4.
- **The same structure explains S1.**
  - Two of the three zone-N cells, L3 k\*=3 and L4 k\*=4, are on the diagonal.
    The third, L5 k\*=4, has the most hops.
  - So baseline error, depth relative to hops, and hop count all move together
    across these 12 cells. S1's ρ = 0.76 cannot tell them apart.
  - **L2 k\*=2 is the clearest counterexample to a baseline-driven account.** Its
    baseline is 0.99985, inside zone P, and every one of its 20 latent runs uses
    a thought.
- **Zone N against zone P:** 37/60 against 73/180 use a thought (Fisher one-sided
  p = 0.004). With the confound above, this does not show that baseline error
  matters.
- **Twin baseline (descriptive only, as preregistered).**
  - Within the 11 mixed cells, the Spearman ρ between a latent run's ISR_any and
    its same-seed baseline's final accuracy (centred within each cell) is +0.17
    (two-sided p = 0.013, 220 runs).
  - The sign is the **opposite** of the original twin hypothesis.
  - 163 of these 220 baselines score exactly 1.000, so ties dominate the
    ranking. It is not interpreted further.

### Addendum, added after the report: a second causal check

This was not preregistered. The numbers come from `src/explore_r4.py`, saved in
`results_r4/exploratory_r4.json`. The exploratory numbers in the section above
are also reproduced there.

- **What it measures.** Every latent run also recorded a necessity ablation at the
  final point: thought j is replaced by its mean over a separate batch of 4,000
  inputs. Below, "drop" is the largest accuracy drop over the run's thoughts.
- **It agrees closely with interchange patching.** Across all 240 latent runs, the
  Spearman ρ between ISR_any and the drop is 0.94.
- **Runs that use a thought** (110):
  - median drop 0.69, smallest 0.20;
  - accuracy after the ablation has median 0.31, below the majority-answer level
    (median 0.44).
- **Runs that bypass their thoughts** (123): median drop 0.00, largest 0.14.
- **Zone P:** 71 of 73 users lose more than 0.20, and 99 of 102 bypassers lose
  less than 0.02.

So zone-P users do not just pass information through a thought. They cannot
answer without it, even though a no-thought model of the same size answers
perfectly.

### Second addendum, added after outside review of the paper draft

None of this was preregistered. It uses R4 data only. The numbers come from
`after_feedback()` in `src/explore_r4.py`, saved under `after_feedback` in
`results_r4/exploratory_r4.json`. A reviewer (another AI model, asked by the
author to critique the draft) raised four points that existing data could
answer.

- **Low ISR means the thought is ignored, not that it matters in some
  non-transferable form.**
  - Of the 123 runs with ISR_any < 0.3, 117 keep A's own answer in at least 90%
    of patched pairs, for every thought (median 1.00, lowest 0.78).
  - Answers that are neither A's nor B's never exceed 13% of pairs for any
    thought (median 0%).
- **Undecided runs drifted toward use during the extra steps.** This corrects
  "settled by the end of the curriculum".
  - Over 235 runs, the median change in ISR_any is 0.00, but the mean is +0.012
    (Wilcoxon p = 0.044).
  - Of the 23 runs that started between 0.1 and 0.9, 19 rose and 4 fell (sign
    test p = 0.003). Examples: 0.52 → 0.96, 0.18 → 0.47, 0.11 → 0.42.
  - Runs that started at or below 0.1 stayed put: of 117, one rose and one fell
    by more than 0.05.
  - Extra training pushed undecided runs toward using a thought, not toward the
    bypass the baselines show is available.
- **Bypassers learn at the baselines' pace; users learn faster.** Curriculum
  length is given relative to the median of the same cell's no-thought baselines.
  The k\*=2 cells sit at the 500-step floor.

  | k\* | users (median ratio) | bypassers (median ratio) | Mann–Whitney p (users shorter) |
  |---|---|---|---|
  | 3 | 0.75 (n=38) | 1.00 (n=38) | 6e-8 |
  | 4 | 0.47 (n=33) | 0.73 (n=26) | 6e-6 |

- **What a used thought contains (probes, presence only).**
  - Every run trained linear probes from each thought to f^i(x). Take the thought
    with the highest ISR_j in each of the 110 users.
  - Its probe recovers f(x) at ≥ 0.9 in 106 runs, and two or more hops in 44.
  - In 72 users that thought is the first one.
  - Because f is resampled per input, f^i(x) cannot be read linearly from x
    alone.
  - Whether the model *reads* a computed node or the start node from the
    thought is not settled by this: same-function patching cannot tell them
    apart. That is what R5's cross-function patching is for.

## Runs, convergence, checks

| item | result |
|---|---|
| runs | 480 = 240 baseline + 240 latent; 12 cells × 20 seeds (400–419) |
| failed runs | 0 |
| re-launches | 2 grid re-launches after container restarts; 8 runs restarted from scratch (details below) |
| settings | all 480 run configs record `cell_seeded`, `extra_steps = 3000`, `extra_lr_decay` and a snapshot |
| compute | 42.0 CPU-hours of recorded run time (17.6 for baselines, 24.4 for latent runs); 10 h 43 min of wall-clock time on 4 workers, restarts included. The prereg estimate was about 43 CPU-hours, about 11 h. |
| latent runs converged, final point | **240/240** |
| latent runs converged, snapshot | 235/240 (L3 39/40, L4 59/60, L5 57/60) |
| identity patch | bitwise exact in every latent run (max diff 0.0) |
| tests | the fast suite passed before the grid (66 passed, `results_r4/tests_pre_run.log`) and again after the figure fix below (66 passed, `results_r4/tests_post_run.log`) |

## Deviations from PREREG_R4

- **No decision rule, threshold, metric, seed or run was changed or dropped.**
- **Two re-launches, both allowed by the prereg** ("re-launched only if its
  process ends without writing its JSON").
  - **What happened:** the cloud container running the grid restarted twice, and
    each restart killed the grid process.
  - **How it was resumed:** each time I re-ran the identical grid command. It
    skips runs whose JSON already exists. The 4 runs in progress at the time
    restarted from scratch with their own seeds.
  - **First restart:** after 174/480 runs. Restarted runs: L4_k2_baseline
    s414–s417.
  - **Second restart:** after 367/480 runs. Restarted runs: L4_k4_latent
    s407–s410.
  - **Where it is recorded:** `results_r4/relaunches.txt`, and as marker lines
    in `results_r4/grid_progress.log`. After each restart the log was appended
    to rather than overwritten.
- **Figure R4-1, after first viewing:** L3k2 and L4k2 fall on the same point,
  and their labels printed on top of each other. Cells that coincide now share
  one label. `analysis_r4.json` is byte-identical before and after this change.
- **The exploratory section** was written after seeing the results.

## What this means for the project

1. **The sharp claim fails.**
   - The project's central idea was that a latent model routes its answer
     through a thought only when a no-thought model of the same size cannot
     solve the task.
   - For multi-step puzzles, with fully trained no-thought models, that is not
     what happens. In cells the no-thought model solves perfectly, about 40% of
     latent runs still depend on a thought.
   - The result is not marginal, and it does not depend on where the zone
     boundary is drawn.
2. **Earlier rounds' support was partly an artifact of the yardstick.**
   - R1–R3 measured "can the no-thought model solve it?" with baselines that
     stopped at the first 0.95 check. The cells that looked hard for no-thought
     models were mostly undertrained, not hard.
   - Trained to a fixed budget, every no-thought baseline in these 12 cells
     averages at least 0.993. Thought use in those cells is unchanged.
   - One-hop puzzles remain the one clean case: their latent models never use
     the thought (0/166 over Phase 1–R3). But one-hop puzzles were not re-run
     here, and they are trivial.
3. **Thought use rarely changes after the curriculum.**
   - 3,000 more steps, with the learning rate decayed to zero, changed it in one
     run out of 235. Undecided runs drifted toward use, though (second addendum),
     and this gentle budget shows stability, not when use was decided.
   - So a latent model does not drop a thought it no longer needs, at least not
     within this budget. Nor does it pick one up once the task is mastered.
4. **What does go with thought use** (exploratory and S4):
   - more hops;
   - depth equal to the number of hops;
   - finishing the curriculum faster.

   This looks more like a path-dependent outcome of training than a response to
   need. That is a hypothesis for a future round, not a finding of this one.
5. **For faithfulness, the practical reading is cautious.**
   - How hard the task is for a no-thought model does not tell you whether a
     given latent model's thoughts are load-bearing. That has to be measured
     model by model, for example with interchange patching.
   - The caveats are the same as in every round: one task family (pointer
     chasing with N = 10), small Pre-LN transformers (L = 2–6), one curriculum,
     and fixed ISR thresholds.

## Setup

- torch 2.15.0+cu132, run on the CPU; Python 3.13.18; 1 thread per run.
- **Training code:** the only change since R1 is the fixed-budget extension in
  `src/train.py` (`extra_steps`, `extra_lr_decay`, snapshot), described in
  PREREG_R4 §7.
- Reproduce with:
  1. `python src/grid.py --workers 4 --root results_r4 --layers 2 3 4 5 6 --kstars 2 3 4 --seeds $(seq 400 419) --cells 2:2 3:2 3:3 4:2 4:3 4:4 5:2 5:3 5:4 6:2 6:3 6:4 --cell_seeded --extra_steps 3000 --extra_lr_decay`
  2. `python src/analyze_r4.py`
