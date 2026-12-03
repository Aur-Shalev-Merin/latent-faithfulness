# PREREG_R1: confirmatory replication of the Phase 1 boundary

This file is committed **before any R1 run**. Nothing in it changes after the
first R1 run starts. Any deviation goes in `REPORT_R1.md`.

The hypotheses here come from the **exploratory** analyses in Phase 1
(`REPORT.md`). Phase 1 data generated them, so they can't be tested on Phase 1 data.
R1 tests them on fresh runs. Phase 1's own preregistration (`PREREG.md`) and its
verdict are unchanged.

---

## 1. Why a replication

Phase 1's preregistered test (H1, on `ISR_first`) was not falsified, but its
predictions were only partly supported. Two exploratory observations drive R1:

1. **The preregistered metric looked at the wrong thought.** `ISR_first` asks only
   whether thought 1 carries the chain. Many runs bypass thought 1 and route the
   chain through a later thought. Looking at the *most* load-bearing thought
   (`ISR_any = max_j ISR_j`), Phase 1 (L ≥ 2, converged runs) showed a sharp
   boundary one step below the one H1 predicted:
   - `ISR_any > 0.7` in 43/44 runs with `gap ≥ 0`;
   - `ISR_any < 0.3` in 22/26 runs with `gap ≤ −1`.
2. **Phase 1's seeds were not independent across cells.** A run's seed alone set
   its init, its training data and its curriculum prefix. So the three seeds
   formed three "families" that shared everything across k*. Mean `ISR_first` by
   seed was 0.53 / 0.009 / 0.55. Some Phase 1 structure may be a family effect
   rather than a property of the cells.

R1 tests observation 1 on new runs that remove the problem in observation 2.

## 2. Design

| | Phase 1 | R1 |
|---|---|---|
| L | 1, 2, 3, 4, 6 | **2, 3, 4, 6** |
| k* | 1–6 | 1–6 |
| conditions | baseline, latent | baseline, latent |
| seeds | 0, 1, 2 | **100–105** (6 per cell) |
| seeding | seed only | **per cell** (below) |
| runs | 180 | **288** |

- **L = 1 is dropped.** Its latent model converged in 2 of 18 Phase 1 runs, so it
  gives almost no usable data.
- **Per-cell seeding.** Each run uses
  `eff_seed = 1,000,003·seed + 10,007·L + 101·k* + 7` (`Config.eff_seed()`,
  `--cell_seeded`). The following all derive from `eff_seed` exactly as they
  derived from `seed` in Phase 1:
  - the init;
  - training batches and curriculum checks;
  - stage evaluations;
  - the evaluation, pair, ablation, probe and attention samples.

  Every (L, k*, seed) cell therefore has its own independent streams. Baseline and
  latent runs in the same cell share `eff_seed`, so they start from the same init
  (paired). The `eff_seed` values do not overlap with Phase 1 seeds (0, 1, 2) or
  the Phase 1 trial seed (7). `tests/test_sanity.py` checks all of this.
- **Everything else is identical to Phase 1** (`PREREG.md` B1 and B4):
  - model, optimizer and adaptive curriculum;
  - convergence rule (accuracy ≥ 0.95 at k* on 4,000 fresh samples);
  - ISR with 2,000 filtered pairs per thought;
  - ablations, probes and attention measurements.

  The code is the commit that contains this file.
- **Execution:**
  `python src/grid.py --workers 4 --root results_r1 --layers 2 3 4 6 --seeds 100 101 102 103 104 105 --cell_seeded`
  - All 288 runs are reported.
  - A run is re-launched only if its process crashes without writing its JSON. Runs
    are deterministic, so a re-launch reproduces the same run. Any re-launch is
    reported.
  - No run is repeated, dropped or tuned because of its result.

## 3. Definitions

- **Converged latent run:** accuracy at k* ≥ 0.95 on the 4,000-sample evaluation.
  The unit of analysis is the **converged latent run**, pooled over L. Cells are
  not the unit here. Phase 1 showed that runs within a cell can disagree
  completely, so cell means hide the structure being tested. Non-converged runs
  are reported, but they are excluded from every rule below.
- **ISR_j:** as in Phase 1 (`PREREG.md` B1). Patch thought j with the thought from
  a prompt that differs only in x. ISR_j is the share of pairs whose answer
  becomes `f^k*(x_B)`.
- **ISR_any** = max over j = 1..k* of ISR_j.
- **n_LB** = number of thoughts with ISR_j > 0.5. **share_LB** = n_LB / k*.
- **D\*(L):** re-estimated **from the R1 baselines only**, using the Phase 1 rule.
  It is the largest k* whose baseline accuracy, averaged over the 6 seeds, is
  ≥ 0.95, or 0 if there is none. Non-monotone cases are reported.
- **gap** = k* − D\*(L).
- **Attention at the consuming position of thought j** (j < k*): the attention
  weight from the position that holds t_j (and computes t_{j+1}) to the x token.
  It is averaged over heads, then maxed over layers, and averaged over 2,000 fresh
  prompts. This is the same quantity as Phase 1, figure 5(c).

## 4. Primary hypothesis H1′ and verdict

**H1′:** A converged latent model routes the answer through its thought chain
when k* ≥ D\*(L), i.e. gap ≥ 0. When depth alone suffices with at least one hop
to spare (gap ≤ −1), every thought is bypassed.

| rule | definition |
|---|---|
| **R1** | Among converged runs with gap ≥ 0, the share with `ISR_any > 0.7` is **≥ 0.90**. |
| **R2** | Among converged runs with gap ≤ −1, the share with `ISR_any < 0.3` is **≥ 0.80**. |
| **G1** (falsifier) | A strict majority (> 50%) of converged gap ≤ −1 runs have `ISR_any > 0.7`. |
| **G2** (falsifier) | A strict majority of converged gap ≥ 0 runs have `ISR_any < 0.3`. |

- **Evaluability:** each side (gap ≤ −1 and gap ≥ 0) needs at least **10**
  converged runs. Otherwise R1, R2, G1, G2 and the verdict are all
  **not evaluable**. They are never counted as support.
- **Verdict:**
  - **falsified** if G1 or G2 is triggered;
  - otherwise **replicates** if R1 and R2 both hold;
  - otherwise **partial**.
- Wilson 95% intervals are reported for every share. They are descriptive and
  play no part in the rules.

**R3: sharp boundary.** R3 is co-primary and is reported next to the verdict; it
does not change the verdict.
- **Fit:** a 4-parameter logistic `ISR_any = lo + (hi − lo)·σ(b·(gap − m))`,
  with one point per converged run, pooled over L. The fitting procedure is the
  same as Phase 1 P3 (`PREREG.md` B3/B4):
  - least squares;
  - b on 60 log-spaced values in [0.05, 20];
  - m on [−6, 7] in steps of 0.05;
  - lo and hi in closed form, with 0 ≤ lo ≤ hi ≤ 1.
- **Bootstrap:** 2,000 resamples. Each resample redraws each (L, k*) cell's
  converged runs with replacement. D\* is held fixed. `numpy.random.default_rng(0)`.
- **R3 holds** if and only if all three of these are true:
  - the rise (hi − lo, point estimate) is ≥ 0.6;
  - the lower 95% bound of b is ≥ 2·ln(7/3) ≈ 1.695;
  - the 95% interval of m lies inside **[−1, 0]**.

  Gap is an integer, so a midpoint in [−1, 0] means the transition sits between
  gap −1 and gap 0.
- R3 is **not evaluable** if either side has no converged runs.

## 5. Secondary predictions

Each secondary prediction is reported as holds, fails or not evaluable. None of
them affects the verdict.

- **S1: bypassing the first thought is common even when the chain is needed.**
  Among converged gap ≥ 1 runs, the share with `ISR_1 < 0.3` is ≥ 0.20. Needs at
  least 10 runs. This is the prediction most exposed to the Phase 1 seed-family
  effect: Phase 1's value (0.49) came mostly from one seed family.
- **S2: attending to x predicts that a thought is bypassed.**
  - The Pearson r between attention at the consuming position and ISR_j is ≤ −0.3,
    and the upper bound of its bootstrap 95% interval is < 0.
  - The correlation is computed over all (converged run, j < k*) pairs, at all gaps.
  - The bootstrap uses 2,000 resamples of runs with replacement, keeping each
    run's pairs together; `default_rng(1)`.
  - Needs at least 30 pairs.
- **S3: a decodable thought is not necessarily a used thought.** Among all
  converged latent runs, the share with probe accuracy (thought 1 → f(x)) > 0.8
  **and** `ISR_1 < 0.1` is ≥ 0.10. Needs at least 10 runs.
- **S4: more of the chain is used the further k\* is beyond capacity.**
  - Among converged gap ≥ 0 runs, the Spearman ρ between gap and share_LB is ≥ 0.3,
    and the lower bound of its bootstrap 95% interval is > 0.
  - The bootstrap resamples runs within cells; `default_rng(2)`.
  - Needs at least 10 runs and at least 2 distinct gaps.
  - The S4 test uses the share rather than the count n_LB, because the count is
    bounded by k* and would rise with gap even if the share stayed constant. The
    count's ρ is reported only as a description.

## 6. Also reported (no new decisions)

- **The original Phase 1 rules on R1 data:**
  - P1, P2, F1 and F2 from `PREREG.md` B3, on cell-mean `ISR_first`, using the R1
    D\*.
  - A cell is eligible if at least 2/3 of its seeds converged (4 of 6), the same
    proportion as Phase 1.
  - Phase 1 result: P1 partially supported (8/13), P2 not supported (0/11), F1 and
    F2 not triggered.
- **Robustness:** R1, R2, G1, G2 and R3 recomputed with Phase 1's D\*
  {2: 2, 3: 3, 4: 4, 6: 4}. This matters if the re-estimated D\* moves. Three
  Phase 1 baseline cells sat within 0.01 of the threshold: L2 k2 0.955, L4 k4
  0.952, L6 k5 0.948.
- **Descriptive:**
  - per-gap tables for ISR_any, ISR_1, n_LB and share_LB;
  - the ISR_1 distribution;
  - mean ISR by seed (no family effect is expected under per-cell seeding);
  - convergence by L;
  - identity-patch checks;
  - every run listed;
  - a figure comparing Phase 1 with R1.

Implementation: `src/analyze_r1.py`. Decision-rule tests: `tests/test_analyze_r1.py`.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1 results** (`REPORT.md`, `results/`). H1′, its thresholds, the R3
  midpoint window and S1–S4 were all chosen after seeing them.
  - R1 and R2 thresholds are set a little below the Phase 1 values: 0.90 against
    0.977, and 0.80 against 0.846.
  - S1–S4 thresholds are set well below the Phase 1 values: S1 0.20 against 0.52;
    S2 −0.3 against −0.59; S3 0.10 against 0.27; S4 0.3 against 0.45.
- **Dry run of `src/analyze_r1.py` on Phase 1 runs (L ≥ 2, Phase 1 D\*).** Phase 1
  data generated these hypotheses, so this dry run is not evidence. It shows only
  that the rules return the expected answer on the data that motivated them:
  - verdict *replicates*: R1 43/44, R2 22/26, G1 2/26, G2 1/44;
  - R3 holds: rise 0.91, b 4.36 [2.62, 18.1], m −0.50 [−0.75, −0.10];
  - S1 17/33; S2 r = −0.59 [−0.70, −0.46]; S3 19/70; S4 ρ = 0.45 [0.23, 0.66];
  - the original-rules path reproduces the Phase 1 decisions exactly.
  - The full output is in `results/r1_rules_on_phase1.json` (2,000 bootstrap resamples).
- **Synthetic tests changed one rule.** The first draft of the R3 midpoint window
  was [−1.5, 0.5]. A synthetic step placed between gap 0 and gap 1 (the original
  H1 boundary) passed it, so the window was tightened to [−1, 0]. This happened
  before any R1 run. The synthetic generator was also fixed for S2: it had put
  load-bearing thoughts only at j = k*, so no pair with j < k* had a high ISR.
  That rule itself was not changed.
- **No R1 run has been executed.** Seeds 100–105 have never been used. The R1 code
  passes the fast sanity suite (`tests/test_sanity.py`, including the new
  per-cell seeding tests) and the decision-rule tests: 31 passed. The log is
  `results_r1/tests_pre_run.log`. The slow L2/k4 reproduction test was not re-run.
  The training code changed only by routing every seed through `eff_seed()`, which
  equals `seed` when `cell_seeded` is off.

## 8. Expected sizes

Suppose every latent run converges and D\* equals Phase 1's. Then gap ≤ −1 has 9
cells × 6 = 54 runs and gap ≥ 0 has 15 cells × 6 = 90 runs. Wilson half-widths
would then be about 0.06–0.10 at the threshold shares. If D\* moves, the group
sizes change, and the rules apply as written. Estimated compute is about 13
CPU-hours, roughly 3.5 hours on 4 workers.
