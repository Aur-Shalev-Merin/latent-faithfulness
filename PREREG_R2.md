# PREREG_R2: does the no-thought baseline's margin predict thought use?

This file is committed **before any R2 run**. Nothing in it changes after the
first R2 run starts. Deviations go in `REPORT_R2.md`.

The hypothesis comes from the exploratory analysis in `REPORT_R1.md`. Phase 1
and R1 both helped generate it, so neither can test it. R2 is new data.

---

## 1. Why this round

R1 confirmed the cell-level structure of Phase 1: the share of runs that use a
thought correlates r = 0.955 across cells. It did not confirm the gap-based law
H1′. That law places the boundary at `gap = k* − D*(L) ≥ 0`, with `D*` defined
by "mean baseline accuracy ≥ 0.95". Two baseline cells sat within 0.02 of that
threshold. Both fell below it with fresh seeds, which moved D\* and the gap
labels with them.

The exploratory reading was that thought use tracks **how close the no-thought
baseline is to perfect** rather than a hard depth count:
- where the baseline is essentially perfect, latent models bypass their
  thoughts;
- where it clearly fails, they use them;
- in between, behaviour is mixed.

R2 tests that reading as a three-zone claim. It makes no prediction for the
middle zone, where both earlier rounds were mixed.

## 2. Design

| | R1 | R2 |
|---|---|---|
| L | 2, 3, 4, 6 | **2, 3, 4, 5, 6** |
| k\* | 1–6 | 1–6 |
| conditions | baseline, latent | baseline, latent |
| seeds | 100–105 | **200–205** (6 per cell) |
| seeding | per cell | per cell (same `eff_seed` formula) |
| runs | 288 | **360** |

- **L = 5 is new.** No L = 5 model has ever been trained in this project, so its
  cells give an out-of-sample check of the zone rule (T5).
- **Everything else is identical to R1 and Phase 1** (`PREREG.md` B1, B4;
  `PREREG_R1.md` §2):
  - model, optimizer and curriculum;
  - convergence rule (accuracy ≥ 0.95 at k\* on 4,000 fresh samples);
  - ISR (2,000 filtered pairs per thought), ablations, probes and attention.

  The `eff_seed` values for seeds 200–205 are distinct from every earlier run, as
  `tests/test_sanity.py` checks.
- **Execution:**
  `python src/grid.py --workers 4 --root results_r2 --layers 2 3 4 5 6 --seeds 200 201 202 203 204 205 --cell_seeded`
  - All 360 runs are reported.
  - A run is re-launched only if its process crashes without writing its JSON.
    Runs are deterministic, so a re-launch reproduces the same run. Any re-launch
    is reported.
- **Compute estimate:** about 21 CPU-hours, roughly 5.5 hours on 4 workers.

## 3. Definitions

- **Converged latent run**, **ISR_j**, **ISR_any** = max_j ISR_j, **n_LB** and
  **share_LB** = n_LB / k\*: as in `PREREG_R1.md` §3. The unit of analysis is the
  converged latent run, pooled over L.
- **Cell baseline accuracy** `b(L, k*)`: the mean accuracy at k\* of that cell's
  6 R2 baseline runs. **Baseline error** `e = 1 − b`. Where a log is needed,
  `log10(max(e, 0.001))`.
- **Zones.** These come from R2's own baselines. No earlier round's baseline is
  used.

  | zone | condition | prediction |
  |---|---|---|
  | **S** (depth suffices with margin) | `b ≥ 0.99` | thoughts bypassed |
  | **F** (depth fails) | `b < 0.95` | thoughts used |
  | **M** (middle) | `0.95 ≤ b < 0.99` | none |

- **D\*(L) and gap:** as in `PREREG_R1.md` §3, from R2 baselines. They are used
  only in T6 and in the carry-over of the R1 rules.

## 4. Primary hypothesis H2 and verdict

**H2:** A converged latent model bypasses its thought chain when the no-thought
baseline of the same size solves the task essentially perfectly (zone S). It
routes the answer through the chain when that baseline clearly fails (zone F).

| rule | definition |
|---|---|
| **Q1** | Among converged zone-S runs, the share with `ISR_any < 0.3` is **≥ 0.85**. |
| **Q2** | Among converged zone-F runs, the share with `ISR_any > 0.7` is **≥ 0.85**. |
| **K1** (falsifier) | A strict majority (> 50%) of converged zone-S runs have `ISR_any > 0.7`. |
| **K2** (falsifier) | A strict majority of converged zone-F runs have `ISR_any < 0.3`. |

- **Evaluability:** zone S and zone F each need at least **10** converged runs.
  Otherwise Q1, Q2, K1, K2 and the verdict are **not evaluable**. They are never
  counted as support.
- **Verdict:**
  - **falsified** if K1 or K2 is triggered;
  - otherwise **supported** if Q1 and Q2 both hold;
  - otherwise **partial**.
- **Reported without a prediction:**
  - the zone-M share with `ISR_any > 0.7`;
  - Wilson 95% intervals for every share.

## 5. Secondary predictions

Each is reported as holds, fails or not evaluable. None of them affects the
verdict.

- **T1: bypassing the first thought is common where depth fails.** Among
  converged zone-F runs, the share with `ISR_1 < 0.3` is ≥ 0.20. Needs at least
  10 runs.
- **T2: attending to x predicts that a thought is bypassed.** Same as
  `PREREG_R1` S2:
  - the Pearson r between the attention from the position holding t_j to x and
    ISR_j is ≤ −0.3;
  - the upper bound of its bootstrap 95% interval is < 0;
  - the correlation is computed over all (converged run, j < k\*) pairs;
  - the bootstrap uses 2,000 resamples of runs, keeping each run's pairs
    together; `default_rng(11)`;
  - needs at least 30 pairs.
- **T3: a decodable thought is not necessarily a used thought.** Among all
  converged latent runs, the share with probe accuracy (thought 1 → f(x)) > 0.8
  and `ISR_1 < 0.1` is ≥ 0.10. Needs at least 10 runs.
- **T4: more of the chain is used the harder the baseline fails.**
  - Among converged zone-F runs, the Spearman ρ between `log10(e)` and share_LB is
    ≥ 0.3, and the lower bound of its bootstrap 95% interval is > 0.
  - The bootstrap resamples runs within cells; `default_rng(12)`.
  - Needs at least 10 runs.
- **T5: the new depth.** Q1 and Q2 are evaluated on the L = 5 runs alone, with
  the same 0.85 thresholds. Each needs at least 6 converged L = 5 runs in its
  zone; otherwise it is not evaluable. The L = 5 cells' zones are reported.
- **T6: margin against gap.** This compares two cell-level rules for predicting
  thought use (`ISR_any > 0.7`) across all converged runs:
  - the **margin rule:** used iff `b < 0.98`;
  - the **gap rule:** used iff `gap ≥ 0`, with R2's D\*.

  T6 holds if the margin rule's run-level agreement is ≥ the gap rule's. The
  difference and a bootstrap interval (within cells, `default_rng(13)`) are
  descriptive. On earlier data the result split: the gap rule won on Phase 1
  (0.957 vs 0.914) and the margin rule won on R1 (0.916 vs 0.846).

## 6. Also reported (no new decisions)

- **The `PREREG_R1` rules on R2 data** (R1–R3, G1, G2, S1–S4 for H1′), with D\*
  re-estimated from R2 baselines, now including L = 5. This is the third test of
  the gap-based law.
- **Robustness:** Q1, Q2, K1 and K2 with zones taken from baselines pooled over
  Phase 1, R1 and R2. L = 5 uses R2 baselines only.
- **Sensitivity** (descriptive): zone thresholds shifted to S ≥ 0.98, S ≥ 0.995,
  F < 0.94 and F < 0.96.
- **Descriptive:**
  - shares by zone × L;
  - the ISR_1 distribution;
  - ISR_any by seed;
  - convergence by L;
  - identity-patch checks;
  - zone-S and zone-F exceptions listed by name;
  - every run listed.

Implementation: `src/analyze_r2.py`. Decision-rule tests:
`tests/test_analyze_r2.py`.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1 and R1 results** (`REPORT.md`, `REPORT_R1.md`). H2, the zone
  thresholds (0.99 and 0.95), the 0.85 shares, the 0.98 margin-rule threshold and
  T1–T6 were all chosen after seeing them.
  - **The 0.99 boundary** comes from the scan in `results_r1/exploratory_r1.json`.
  - **The 0.95 boundary** is the existing convergence and D\* threshold.
  - **The 0.85 shares** are below both earlier rounds' values.
- **Dry runs of `src/analyze_r2.py` on the earlier data.** Each round was treated
  as its own dataset, with zones from its own baselines. These rounds generated
  H2, so the dry runs are not evidence. The values are:

  | | Phase 1 (L ≥ 2) | R1 |
  |---|---|---|
  | verdict | supported | supported |
  | zone sizes S / M / F | 20 / 17 / 33 | 54 / 12 / 77 |
  | Q1 | 20/20 | 50/54 = 0.93 |
  | Q2 | 33/33 | 72/77 = 0.94 |
  | K1 | 0/20 | 4/54 |
  | K2 | 0/33 | 2/77 |
  | zone-M share using thoughts | 0.71 | 0.75 |
  | T1 | 0.52 | 0.45 |
  | T2 | −0.59 | −0.47 |
  | T3 | 0.27 | 0.13 |
  | T4 | 0.62 | 0.56 |
  | T5 | not evaluable (no L = 5) | not evaluable (no L = 5) |
  | T6 | fails (0.914 vs 0.957) | holds (0.916 vs 0.846) |

  Sensitivity: with S ≥ 0.98, the Phase 1 verdict becomes partial (Q1 = 0.76);
  every other shifted threshold leaves both verdicts at supported.
  The full outputs are in `results_r2/prereg_dryruns/` (2,000 bootstrap resamples).
- **Code changes found by tests before this commit.** Importing `analyze_r2`
  originally overwrote `analyze_r1`'s module-global layer list. That broke the R1
  tests when both ran in one session, so the override is now scoped to R2 calls.
  The R1 decision code and its results are unchanged. A synthetic-world threshold
  in `tests/test_analyze_r2.py` was also aligned with the 0.98 margin rule. No
  decision rule changed.
- **No R2 run has been executed.** Seeds 200–205 and L = 5 have never been used.
  The fast test suite passes: 40 tests, logged in `results_r2/tests_pre_run.log`.
