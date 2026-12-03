# REPORT_R1: confirmatory replication of the Phase 1 boundary

Preregistration: `PREREG_R1.md` (commit `bf3b4fa`), committed before any R1 run.
Analysis: `src/analyze_r1.py`, which implements the preregistered rules.
Exploratory follow-ups: `src/explore_r1.py`. No decision depends on them.
All numbers below come from `results_r1/analysis_r1.json` and
`results_r1/exploratory_r1.json`.

## Verdict

**H1′: partial.** It did not replicate as stated, and it was not falsified.

| rule | result | value |
|---|---|---|
| R1: ≥ 90% of gap ≥ 0 runs have ISR_any > 0.7 | **fails** | 82/101 = 0.81 [0.72, 0.88] |
| R2: ≥ 80% of gap ≤ −1 runs have ISR_any < 0.3 | **holds** | 39/42 = 0.93 [0.81, 0.98] |
| G1: majority of gap ≤ −1 runs have ISR_any > 0.7 | not triggered | 3/42 = 0.07 |
| G2: majority of gap ≥ 0 runs have ISR_any < 0.3 | not triggered | 15/101 = 0.15 |
| R3: sharp boundary between gap −1 and 0 | **fails** (midpoint) | rise 0.91 ✓; b 3.2, CI [1.75, 18.1] ✓; midpoint 0.10, CI [−0.15, 0.25] ✗ |

Brackets are Wilson 95% intervals for shares and bootstrap 95% intervals for the
fit.

**All four secondary predictions hold:**

| | prediction | result |
|---|---|---|
| S1 | ≥ 20% of gap ≥ 1 runs bypass thought 1 (ISR_1 < 0.3) | 35/77 = 0.45 |
| S2 | attention to x at a thought's consuming position predicts bypass (r ≤ −0.3, CI < 0) | r = −0.47 [−0.56, −0.38], 358 pairs, 119 runs |
| S3 | ≥ 10% of runs decode f(x) from thought 1 (probe > 0.8) but don't use it (ISR_1 < 0.1) | 18/143 = 0.13 |
| S4 | the share of load-bearing thoughts grows with gap (ρ ≥ 0.3, CI > 0) | ρ = 0.54 [0.44, 0.64] |

**Original Phase 1 rules (PREREG.md B3) on R1 data.** H1 is again not falsified:
- P1 partially supported (9/11);
- P2 not supported (1/13);
- F1 not triggered (0/11);
- F2 not triggered (1/13).

**Preregistered robustness check with Phase 1's D\*: replicates.**
- R1 holds: 81/89 = 0.91.
- R2 holds: 50/54 = 0.93.
- R3 holds: midpoint −0.45 [−0.70, −0.10], b CI [2.37, 14.7].

![ISR vs gap](results_r1/figures/figR1_2_isr_vs_gap.png)

## Why R1 failed: D\* moved

The phenomenon is the same as in Phase 1. Only the gap labels moved, because
`D*` is a hard threshold on a noisy quantity.

**D\*(L) estimates:**

| L | Phase 1 D\* | R1 D\* | the cell that moved |
|---|---|---|---|
| 2 | 2 | 2 | none |
| 3 | 3 | **2** | k\*=3 baseline: 0.966 in Phase 1 → **0.943** [0.933–0.952] in R1 |
| 4 | 4 | **3** | k\*=4 baseline: 0.951 in Phase 1 → **0.928** [0.876–0.958] in R1 |
| 6 | 4 | 4 | none |

- **Two cells were relabelled gap 0.** L3 k\*=2 and L4 k\*=3 have near-perfect
  baselines (1.000 and 0.997), so depth alone handles them with room to spare.
  Their latent models bypass the thoughts, as Phase 1 would predict for gap ≤ −1
  cells: **1 of 12** runs uses a thought.
- **Without those two cells, the gap ≥ 0 share is 81/89 = 0.91,** which passes
  the 0.90 threshold. The R1 failure comes entirely from them.
- **At gap 0, the four cells are now split:** L2k2 5/6, L3k2 0/6, L4k3 1/6,
  L6k4 4/6. That puts the fitted midpoint at gap 0 itself (0.10), not between
  −1 and 0.
- **The two phases agree cell by cell.** Across the 24 cells (L ≥ 2), the share
  of runs that use a thought correlates **r = 0.955** between Phase 1 and R1.
  Baseline accuracy correlates r = 0.985.

![Phase 1 vs R1 by gap](results_r1/figures/figR1_4_phase1_vs_r1.png)

**How to read this.** H1′ tied the boundary to D\*, defined as "mean baseline
accuracy ≥ 0.95". Two Phase 1 cells sat just above that line and fell just below
it with 6 fresh seeds. The prediction, as preregistered, does not survive that
re-estimate. The underlying pattern does:
- models whose no-thought counterpart is essentially perfect bypass their
  thoughts;
- models in cells where the no-thought baseline clearly fails use them;
- the cells in between are mixed.

That is a weaker and less crisp claim than H1′, which said the run's gap
decides whether thoughts are used.

## The seed-family effect is gone; the run-level findings are not

- **No family effect.** Mean ISR_1 by seed is now 0.27–0.42. In Phase 1 it was
  0.53 / 0.009 / 0.55 for seeds 0 / 1 / 2. Mean ISR_any by seed is 0.56–0.64. Per-cell seeding
  removed the family effect.
- **Bypassing thought 1 is not a family artifact.**
  - ISR_1 is still bimodal across runs: 90 runs < 0.1, 46 runs > 0.9, and only 7
    between.
  - 45% of gap ≥ 1 runs still bypass thought 1. In Phase 1 the figure was 49%.
  - When thoughts are needed, the chain often enters at a later thought.
- **Within a cell, the paired baseline does not predict which latent runs use
  their thoughts.** Each latent run has a twin baseline with the same init and
  data stream. In the 9 mixed cells (54 runs), the twin's accuracy does not
  predict ISR_any: ρ = 0.20, p = 0.15. Exploratory.

## Exploratory (not preregistered)

**A continuous predictor.** These thresholds were scanned on both datasets
after seeing R1, so they are optimistically biased:
- **Rules that predict thought use from the cell's mean baseline accuracy** (use
  thoughts iff it is below t):
  - t = 0.98–0.99 agrees with 92% of R1 runs and 91–93% of Phase 1 runs;
  - gap ≥ 0 with R1's D\* agrees with 85% of R1 runs;
  - gap ≥ 0 with Phase 1's D\* agrees with 92% of R1 runs and 96% of Phase 1
    runs.
- **No clean separation either.** Figure R1-5 shows that cells with baseline
  error between 1% and 3% (mostly L = 6) are mixed. A continuous margin mainly
  avoids the instability of the D\* threshold. Turning it into a claim needs a
  new preregistered test on new runs.

![baseline margin](results_r1/figures/figR1_5_exploratory_baseline_margin.png)

**D\* is not a hard capacity limit.** Two converged runs at positive gap bypass
every thought:

| run | gap | latent accuracy | ISR_any | largest drop from mean-ablating a thought | best baseline in the cell |
|---|---|---|---|---|---|
| L6_k6_latent_s100 | 2 | 0.987 | 0.007 | 0.0003 | 0.944 |
| L4_k4_latent_s103 | 1 | 0.9515 | 0.017 | 0.001 | 0.958 |

- **L6_k6_latent_s100** solves 6 hops with 6 layers better than any of the 6
  baselines in its cell, without using the content of its thoughts. Zero-ablating
  thought 2 does cost 7.9 points, so the thought positions are not entirely inert.
- **So D\*(L) measures what baseline training reaches under this budget and
  curriculum,** not what an L-layer transformer can compute. "Gap" inherits that
  caveat.

## Runs, convergence, checks

| item | result |
|---|---|
| runs | 288 = 144 baseline + 144 latent |
| seeds | 100–105, per-cell seeding |
| crashes | 0 |
| re-launches | 0 |
| wall time | 250 min on 4 workers (16.4 CPU-hours) |
| latent runs converged | **143/144** |
| identity patch | bitwise exact in all 144 latent runs (max diff 0.0) |

- **The one non-converged run** is `L3_k3_latent_s104`, at 0.945. It passed the
  500-sample stage check and then scored just under 0.95 on the 4,000-sample
  evaluation. This is the known rule consequence noted in `PREREG.md` B4. It is
  excluded from the rules and listed in `analysis_r1.md`.
- **Pre-run tests:** 31 fast tests passed, logged in
  `results_r1/tests_pre_run.log`.
- **D\* is monotone for every L.** Per-cell accuracy heatmaps are in
  `figures/figR1_1_accuracy.png`.
- **Every run** is listed in `results_r1/analysis_r1.md`. Per-run JSONs are in
  `results_r1/runs/`.

## Deviations from PREREG_R1

- **No decision rule, threshold, metric, seed or run was changed or dropped.**
- **Figure R1-2:** after I first viewed it, the legend was moved off the data.
  This is cosmetic, and every number is unchanged.
- **`src/explore_r1.py` and figure R1-5** were written after seeing the results.
  They are labelled exploratory throughout.
- **Compute:** PREREG_R1 §8 estimated ~3.5 h. The grid took 4.2 h.

## What this means for the project

1. **The Phase 1 cell-level structure is real.** It replicated across 288 fresh,
   independently seeded runs, with r = 0.955 cell by cell.
2. **Most claims carry over to independent seeds.** These are: the qualitative
   claim (thoughts are bypassed when depth suffices with margin and used when it
   doesn't); the mechanism claims S2 and S4; and the probe warning S3.
3. **"The boundary is gap ≥ 0" is not reliable as a law.** It depends on a D\*
   threshold that moves with ±0.02 of baseline accuracy. A follow-up should
   preregister a continuous predictor. Examples are the cell's baseline error,
   or a D\* defined with more baseline seeds and a margin. It should be tested
   on new runs, with Phase 1 and R1 disclosed as the data that suggested it.
4. **Which runs in a mixed cell use their thoughts looks stochastic.** It is not
   explained by init or data order, as far as the paired twin shows.

## Setup

- torch 2.15.0, Python 3.13, CPU only, 1 thread per run.
- The code is at the commit that adds this report. The training code is
  identical to Phase 1, except that every random stream goes through
  `eff_seed()`.
- Reproduce with:
  1. `python src/grid.py --workers 4 --root results_r1 --layers 2 3 4 6 --seeds 100 101 102 103 104 105 --cell_seeded`
  2. `python src/analyze_r1.py`
  3. `python src/explore_r1.py`
