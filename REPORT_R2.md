# REPORT_R2: preregistered test of the baseline-margin hypothesis

Preregistration: `PREREG_R2.md` (commit `92eb07f`), committed before any R2 run.
Analysis: `src/analyze_r2.py`, which implements the preregistered rules.
Exploratory follow-ups: `src/explore_r2.py`. No decision depends on them.
All numbers below come from `results_r2/analysis_r2.json` and
`results_r2/exploratory_r2.json`.

## Verdict

**H2: supported.** Q1 and Q2 hold, and neither falsifier is triggered. Q1 holds
narrowly.

| rule | result | value |
|---|---|---|
| Q1: ≥ 85% of zone-S runs have ISR_any < 0.3 | **holds** (by 2 runs) | 57/65 = 0.88 [0.78, 0.94] |
| Q2: ≥ 85% of zone-F runs have ISR_any > 0.7 | **holds** | 72/74 = 0.97 [0.91, 0.99] |
| K1: majority of zone-S runs have ISR_any > 0.7 | not triggered | 8/65 = 0.12 |
| K2: majority of zone-F runs have ISR_any < 0.3 | not triggered | 1/74 = 0.01 |
| zone M (no prediction): share with ISR_any > 0.7 | reported | 22/34 = 0.65 [0.48, 0.79] |

- **Zones** come from R2's own baselines:
  - S: cell baseline mean ≥ 0.99;
  - F: below 0.95;
  - M: in between.
- **Brackets** are Wilson 95% intervals.
- **Converged latent runs:** 173 of 180, split across zones as
  S / M / F = 65 / 34 / 74.
- **Q1's margin is thin.** The Wilson interval's lower end (0.78) is below the
  0.85 threshold. With 2 more zone-S runs using a thought, Q1 would have failed.

![ISR vs baseline error](results_r2/figures/figR2_2_isr_vs_baseline_error.png)

**Robustness** (preregistered): with zones taken from baselines pooled over
Phase 1, R1 and R2, the verdict is still supported.
- Q1: 61/71 = 0.86.
- Q2: 77/80 = 0.96.
- K1: 10/71.
- K2: 2/80.

**Sensitivity** (descriptive): every shifted threshold also gives **supported**.

| thresholds | zone sizes S / M / F | Q1 | Q2 |
|---|---|---|---|
| S ≥ 0.98 | 71 / 28 / 74 | 0.86 | 0.97 |
| S ≥ 0.995 | 48 / 51 / 74 | 0.94 | 0.97 |
| F < 0.94 | 65 / 40 / 68 | 0.88 | 0.97 |
| F < 0.96 | 65 / 22 / 86 | 0.88 | 0.95 |

## Secondary predictions

| | prediction | result | value |
|---|---|---|---|
| T1 | ≥ 20% of zone-F runs bypass thought 1 (ISR_1 < 0.3) | **holds** | 37/74 = 0.50 |
| T2 | attending to x predicts that a thought is bypassed (r ≤ −0.3, CI < 0) | **holds** | r = −0.58 [−0.65, −0.49], 423 pairs, 143 runs |
| T3 | ≥ 10% of runs decode f(x) from thought 1 (probe > 0.8) but don't use it (ISR_1 < 0.1) | **holds** | 29/173 = 0.17 |
| T4 | in zone F, more of the chain is used the harder the baseline fails (ρ ≥ 0.3, CI > 0) | **holds** (narrowly) | ρ = 0.30 [0.12, 0.48] |
| T5 | Q1 and Q2 on the new depth L = 5 alone | **Q1 fails**, Q2 holds | Q1 14/17 = 0.82; Q2 9/9 |
| T6 | the margin rule (b < 0.98) agrees with thought use at least as well as the gap rule | **holds, as a tie** | 0.884 vs 0.884 |

- **T5:** the L = 5 zone-S failure comes from one cell. L5 k\*=3 has a baseline of
  0.991, just inside zone S, and 3 of its 5 converged runs use a thought. In zone
  F, L = 5 behaves as predicted: 9/9 runs use a thought.
- **T6 cannot tell the rules apart on R2.** They make the same prediction for
  every R2 cell, so their agreement is identical. The difference's bootstrap
  interval is [0, 0]. T6 "holds" only because a tie meets the preregistered `≥`.
  Across the three rounds the score is now: the gap rule won on Phase 1, the
  margin rule won on R1, and R2 is a tie.

![secondary](results_r2/figures/figR2_3_secondary.png)

## The gap-based law (PREREG_R1 rules) on R2 data

This is the third test of H1′, with D\* re-estimated from R2's baselines:
D\*(L) = 2, 3, 4, 4, 4 for L = 2, 3, 4, 5, 6.

| rule | result | value |
|---|---|---|
| R1: ≥ 90% of gap ≥ 0 runs have ISR_any > 0.7 | **holds** (by 1 run) | 92/102 = 0.90 [0.83, 0.95] |
| R2: ≥ 80% of gap ≤ −1 runs have ISR_any < 0.3 | **holds** | 61/71 = 0.86 [0.76, 0.92] |
| G1, G2 (falsifiers) | not triggered | 10/71, 8/102 |
| R3: sharp boundary between gap −1 and 0 | **fails** (steepness) | rise 0.99 ✓; midpoint −0.55 [−0.80, −0.30] ✓; b 1.93, CI [1.43, 2.90] ✗ (needs CI lower bound ≥ 1.695) |
| S1–S4 | all hold | S1 0.50, S2 r = −0.58, S3 0.17, S4 ρ = 0.56 |

The H1′ verdict on R2 is **replicates**, but R3 fails. R3 is reported next to the
verdict and does not change it.

**This replication depends on two cells landing just above 0.95.** R2's D\*
equals Phase 1's because:
- L3 k\*=3 has a baseline mean of **0.9511**;
- L4 k\*=4 has a baseline mean of **0.9512**.

Each is 0.001 above the D\* threshold. In R1 the same cells were 0.943 and
0.928. Applied to R2's data with R1's D\*, the gap rule's R1 share falls to
83/100 (exploratory, L = 2, 3, 4, 6). The three-zone rule puts both cells in
zone M, so H2's verdict does not depend on them.

## How the three rounds compare (exploratory)

![all rounds](results_r2/figures/figR2_4_exploratory_all_rounds.png)

Each point is one cell in one round. Marker size scales with the number of
converged runs.

- **The cell-level pattern replicates a third time.** The share of runs that use
  a thought correlates across the 24 shared cells:
  - Phase 1 vs R1: r = 0.95;
  - R1 vs R2: r = 0.92;
  - Phase 1 vs R2: r = 0.85.

  Baseline means correlate at r ≥ 0.97 for every pair.
- **Zone-S exceptions sit almost entirely in cells with 0.99 ≤ b < 0.999.**

  | round | cells with b ≥ 0.999 | cells with 0.99 ≤ b < 0.999 |
  |---|---|---|
  | Phase 1 | 0/20 runs use a thought | no runs |
  | R1 | 1/36 | 3/18 |
  | R2 | 1/36 | 7/29 |

  So "essentially perfect" behaves more like b ≥ 0.999 than b ≥ 0.99. This split
  was chosen after seeing R2 and is not a tested claim.
- **The middle zone is unstable even at the cell level.** L6 k\*=4 kept a baseline
  of 0.975–0.981 in every round. Its share of runs using a thought was:
  - Phase 1: 3/3;
  - R1: 4/6;
  - R2: 0/5.
- **The paired twin again does not predict thought use within mixed cells.**
  Each latent run's twin baseline shares its init and data stream. Across 10
  mixed cells (57 runs), the twin's accuracy does not predict ISR_any:
  ρ = 0.20, p = 0.13. In R1 the figures were ρ = 0.20, p = 0.15.
- **A zone-F run bypassed every thought, in the same cell as R1's bypass run.**

  | run | latent accuracy | ISR_any | largest drop from ablating a thought | cell baseline mean | best baseline in the cell |
  |---|---|---|---|---|---|
  | L6_k6_latent_s205 | 0.960 | 0.026 | 0.010 | 0.927 | 0.957 |

  The cell is L6 k\*=6, where R1's L6_k6_latent_s100 also bypassed every
  thought. Here the latent run roughly matches the best of its 6 baselines. That
  is consistent with R1's point: in this cell, a 6-layer model can sometimes
  solve 6 hops without thoughts. The other zone-F miss is L4_k5_latent_s203. Its
  ISR_any of 0.46 is between the thresholds, and mean-ablating thought 1 costs
  35 points, so that run partly uses its thought.

## Runs, convergence, checks

| item | result |
|---|---|
| runs | 360 = 180 baseline + 180 latent |
| seeds | 200–205, per-cell seeding |
| failed runs | 0 |
| re-launches | 4, after a container restart (see Deviations) |
| compute | 22.4 CPU-hours; 340 min of grid time on 4 workers, over two launches |
| latent runs converged | **173/180** (L2 36/36, L3 36/36, L4 35/36, **L5 31/36**, L6 35/36) |
| identity patch | bitwise exact in every latent run (max diff 0.0) |

- **The 7 non-converged runs** are listed in `analysis_r2.md` and excluded from
  every rule:
  - L4_k5_s205 0.9490;
  - L5_k3_s200 0.9435;
  - L5_k4_s201 0.9495;
  - L5_k6_s200 0.9483;
  - L5_k6_s203 0.9225;
  - L5_k6_s205 0.8008;
  - L6_k4_s201 0.9490.

  Five of the seven are L = 5. This is descriptive; no rule depends on it.
- **ISR_1 is still bimodal:** 110 runs are below 0.1, 47 are above 0.9, and 16
  are in between.
- **No seed effect:** mean ISR_any by seed is 0.56–0.61.
- **D\* is a clean prefix for every L:** for each L, the k\* values whose cell
  baseline is ≥ 0.95 are exactly 1 to D\*(L). See
  `figures/figR2_1_cells.png`.
- **Tests:** 40 fast tests passed before the grid (`results_r2/tests_pre_run.log`)
  and again after the figure fix below.

![cells](results_r2/figures/figR2_1_cells.png)

## Deviations from PREREG_R2

- **No decision rule, threshold, metric, seed or run was changed or dropped.**
- **The container restarted at run 250/360.** The 4 runs in progress were killed
  before writing their JSON:
  - L5_k1_latent_s204;
  - L5_k1_latent_s205;
  - L4_k6_latent_s200;
  - L4_k6_latent_s201.

  I resumed `grid.py` with the same command. It skips finished runs, so these 4
  ran again from scratch and the other 106 ran for the first time. The partial
  logs are kept in `results_r2/interrupted_logs/`, and the first launch's progress
  log in `grid_progress_part1.log`.
  - **Consistency with the partial logs:** the two L5_k1 logs had reached stage 1
    at steps 250 and 500, and the reruns finished at steps 250 and 500. The two
    L4_k6 logs were empty.
  - **Determinism in the restarted container:** I reran the finished
    L5_k2_latent_s203. The saved weights were byte-identical, and the JSON
    matched in every field except timing.
- **Figures, after first viewing:**
  - the figR2_2 legend omitted L = 5 because it was built from the Phase 1 + R1
    panel, so it now uses the R2 panel's entries;
  - the statistic labels in figR2_3 got a background box.

  `analysis_r2.json` is byte-identical before and after this change.
- **Written after seeing the results:** `src/explore_r2.py` and figure R2-4. They
  are labelled exploratory throughout.
- **Compute:** the prereg estimated about 21 CPU-hours and 5.5 h. The grid used
  22.4 CPU-hours and 5.7 h of grid time, plus the restart downtime.

## What this means for the project

1. **The baseline-margin formulation survived a preregistered test** on new
   seeds and a never-trained depth. A latent model bypasses its thoughts when the
   no-thought model of the same size solves the task essentially perfectly. It
   uses them when that baseline clearly fails. Across zones S and F in R2, the
   prediction is right for 129 of 139 runs.
2. **The edge of zone S is soft.** Q1 passed by 2 runs. The L = 5 check (T5)
   failed on one cell at b = 0.991. In R1 and R2, almost all zone-S exceptions
   sit between 0.99 and 0.999. A sharper claim with b ≥ 0.999 is suggested by the
   data but untested.
3. **The middle zone (0.95 ≤ b < 0.99) is genuinely unpredictable**, from run to
   run and even from round to round at the cell level (L6 k\*=4). Nothing measured
   here explains which runs use their thoughts, including the twin baseline.
4. **The gap law passed this round only because D\* landed, by 0.001, on Phase
   1's values.** It is the more fragile statement. The three-zone rule makes no
   claims about the cells that move D\*. Head to head (T6), the two rules have now
   gone gap, margin, tie, so neither is shown to be better.
5. **The mechanism findings replicated a third time:**
   - attending to x at a thought's consuming position predicts bypass (T2/S2);
   - more of the chain is used the harder depth fails (T4/S4);
   - thoughts can be decodable without being used (T3/S3);
   - thought 1 is often skipped (T1/S1).

## Setup

- torch 2.15.0+cu132, run on the CPU; Python 3.13.18; 1 thread per run.
- The training code is unchanged since R1.
- Reproduce with:
  1. `python src/grid.py --workers 4 --root results_r2 --layers 2 3 4 5 6 --seeds 200 201 202 203 204 205 --cell_seeded`
  2. `python src/analyze_r2.py`
  3. `python src/explore_r2.py`
