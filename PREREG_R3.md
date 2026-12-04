# PREREG_R3: is "essentially perfect" a 0.999 boundary?

This file is committed **before any R3 run**. Nothing in it changes after the
first R3 run starts. Deviations go in `REPORT_R3.md`.

The hypothesis comes from the exploratory analysis in `REPORT_R2.md`. Phase 1, R1
and R2 all helped generate it, so none of them can test it. R3 is new data.

---

## 1. Why this round

R2 supported H2: latent models bypass their thoughts when the same-size
no-thought baseline is at least 0.99 accurate (zone S). The support was narrow,
though: Q1 held by 2 runs.

The exploratory split in `REPORT_R2.md` suggested where the exceptions come from:

| cell baseline mean b | Phase 1 | R1 | R2 |
|---|---|---|---|
| b ≥ 0.999 | 0/20 runs use a thought | 1/36 | 1/36 |
| 0.99 ≤ b < 0.999 | no runs | 3/18 | 7/29 |

If that pattern is real, "essentially perfect" means within 0.001 of perfect,
not within 0.01. Thought bypass would be near-universal only above 0.999, and a
real minority of runs would use a thought between 0.99 and 0.999. The split was
chosen after seeing R2, so R3 tests it on new seeds.

## 2. Design

- **Cells.** R3 runs the 13 cells whose baseline mean reached ≥ 0.98 in at
  least one earlier round. These are the only cells that can plausibly land in
  zone P or zone N:

  | L | k\* |
  |---|---|
  | 2 | 1 |
  | 3 | 1, 2 |
  | 4 | 1, 2, 3 |
  | 5 | 1, 2, 3 |
  | 6 | 1, 2, 3, 4 |

  The other 17 cells of the L = 2–6 grid are not run. Their baselines never
  reached 0.98, and zone F has been tested in three rounds.
- **Seeds and runs.** There are **20 seeds per cell (300–319)** and two
  conditions (baseline and latent), so **520 runs**. Seeding is per cell, with
  the same `eff_seed` formula as R1 and R2. The values are distinct from every
  earlier run, as `tests/test_sanity.py` checks.
  - **Why 20 seeds:** more runs per cell give a more precise cell baseline mean
    and more runs in the near-perfect band, whose size the design cannot fix in
    advance.
- **Everything else is identical to R2** (`PREREG_R2.md` §2):
  - model, optimizer and curriculum;
  - convergence rule (accuracy ≥ 0.95 at k\* on 4,000 fresh samples);
  - ISR (2,000 filtered pairs per thought), ablations, probes and attention.
- **Execution:**
  `python src/grid.py --workers 4 --root results_r3 --layers 2 3 4 5 6 --seeds $(seq 300 319) --cells 2:1 3:1 3:2 4:1 4:2 4:3 5:1 5:2 5:3 6:1 6:2 6:3 6:4 --cell_seeded`
  - All 520 runs are reported.
  - A run is re-launched only if its process ends without writing its JSON, for
    example after a container restart. Re-launching means resuming `grid.py`
    with the same command, which skips finished runs. Runs are deterministic, so
    a re-launch reproduces the same run. Every re-launch is reported.
- **Compute estimate:** about 10–11 CPU-hours, roughly 3 hours on 4 workers. This
  is based on the mean per-run times of these cells in R2.

## 3. Definitions

- **Converged latent run**, **ISR_j** and **ISR_any** = max_j ISR_j: as in
  `PREREG_R1.md` §3.
  - A run **uses a thought** if ISR_any > 0.7.
  - A run **bypasses its thoughts** if ISR_any < 0.3.
- **Cell baseline mean** `b(L, k*)`: the mean accuracy at k\* of that cell's 20
  R3 baseline runs. No earlier round's baseline is used for the decision rules.
- **Zones.**

  | zone | condition | prediction |
  |---|---|---|
  | **P** (perfect) | `b ≥ 0.999` | thoughts bypassed in nearly all runs |
  | **N** (near-perfect) | `0.99 ≤ b < 0.999` | a clearly larger minority of runs use a thought |
  | **B** (below) | `b < 0.99` | none |

- **Zone sizes cannot be controlled.** They depend on where the R3 baselines
  land. In earlier rounds, 6–7 of these cells were in P and 0–5 were in N.

## 4. Primary hypothesis H3 and verdict

**H3:** When the same-size no-thought baseline is perfect to within 0.001, a
converged latent model bypasses its thoughts in nearly every run. When the
baseline is near-perfect but not perfect (0.99 ≤ b < 0.999), a clearly larger
minority of runs route the answer through a thought.

| rule | definition |
|---|---|
| **A1** | Among converged zone-P runs, the share that bypass their thoughts (ISR_any < 0.3) is **≥ 0.95**. |
| **A2** | Among converged zone-N runs, the share that use a thought (ISR_any > 0.7) is **≥ 0.10**, **and** it exceeds the zone-P share by a one-sided Fisher exact test on the 2 × 2 table (zone N vs P × used vs not) with **p < 0.05**. |
| **KA** (falsifier) | More than **10%** of converged zone-P runs use a thought. |
| **KB** (falsifier) | The zone-N share that use a thought is **≤** the zone-P share. |

- **Evaluability:** zone P needs at least **30** converged runs and zone N at
  least **15**. Otherwise A1, A2, KA, KB and the verdict are **not evaluable**.
  They are never counted as support.
- **Verdict:**
  - **falsified** if KA or KB is triggered;
  - otherwise **supported** if A1 and A2 both hold;
  - otherwise **partial**.
- **Reported without a decision:**
  - Wilson 95% intervals for every share;
  - the zone-B shares;
  - the N − P difference in the share that use a thought, with a 95% interval
    from a bootstrap that resamples whole cells within each zone (2,000
    resamples, `default_rng(21)`). The Fisher test treats runs as independent,
    while earlier rounds show that thought use clusters by cell. This interval
    shows how much that matters.

## 5. Secondary predictions

Each is reported as holds, fails or not evaluable. None of them affects the
verdict.

- **U1: the R2 rule, fourth test.**
  - PREREG_R2's Q1 is applied to R3: among converged runs with b ≥ 0.99
    (zones P and N together), the share that bypass their thoughts is ≥ 0.85.
  - K1 (a majority use a thought) is reported.
  - Needs at least 10 runs.
- **U2: which cells use thoughts is reproducible.**
  - Across the 13 cells, the Pearson r between R3's share using a thought and
    the share pooled over all earlier runs in the same cell is ≥ 0.5. The pooled
    share uses Phase 1, R1 and R2, or R2 only for L = 5.
  - Needs at least 8 cells, with shares that are not constant.
  - This is an open question. On these cells, R1 against Phase 1 gives
    r = 0.94, but R2 against Phase 1 + R1 gives r = 0.10. Most of the
    difference comes from L6 k\*=4, which went 3/3, then 4/6, then 0/5.
- **U3: the paired twin predicts thought use within mixed cells.**
  - A mixed cell is one where at least one converged run uses a thought and at
    least one does not.
  - For each converged run in a mixed cell, take its twin baseline's accuracy
    (same `eff_seed`, so the same init and data stream) minus the cell mean.
  - The Spearman ρ between this and ISR_any is > 0, with one-sided p < 0.05.
  - Needs at least 20 runs.
  - The prior hint is weak. Over all cells, R1 and R2 each gave ρ = 0.20, with
    p = 0.15 and 0.13 (exploratory). On these 13 cells the dry runs give
    ρ = 0.24 (R1) and 0.33 (R2).

## 6. Also reported (no new decisions)

- **Robustness:** A1, A2, KA and KB with zones from baselines pooled over Phase
  1, R1, R2 and R3.
- **Sensitivity** (descriptive): the zone-P boundary at 0.998 and at 0.9995,
  and the zone-N lower boundary at 0.985 and at 0.995.
- **Descriptive:**
  - a per-cell table: b to 4 decimals, its SD and minimum, the zone, converged
    runs, and the counts using and bypassing thoughts;
  - zone-P runs that use a thought, listed by name;
  - convergence by L;
  - identity-patch checks;
  - ISR_any by seed;
  - every run listed.

Implementation: `src/analyze_r3.py`. Decision-rule tests:
`tests/test_analyze_r3.py`.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1, R1 and R2 results** (`REPORT.md`, `REPORT_R1.md`,
  `REPORT_R2.md`). H3, the cell list, the 0.999 boundary and every threshold were
  chosen after seeing them.
  - **The 0.999 boundary** comes from the band split in `REPORT_R2.md`.
  - **A1's 0.95** is below the pooled zone-P bypass share in R1 + R2
    (70/72 = 0.97). Every earlier zone-P use came from one cell, L4 k\*=2, which
    used a thought in 1/6 runs in both R1 and R2.
  - **A2's 0.10** is below the earlier zone-N shares (0.17 and 0.24).
  - **The cell list** is fixed by the rule in §2, applied to the earlier rounds.
- **Dry runs of `src/analyze_r3.py` on the earlier data.** Each round was treated
  as its own dataset, using its own baselines and the same 13 cells. These
  rounds generated H3, so the dry runs are not evidence. For U2, each round was
  compared with the other two, not only with earlier ones. The values are:

  | | Phase 1 | R1 | R2 |
  |---|---|---|---|
  | verdict | not evaluable (no zone-N runs) | partial (A2 fails) | supported |
  | zone sizes P / N / B | 20 / 0 / 9 | 36 / 18 / 6 | 36 / 29 / 11 |
  | A1: zone-P runs bypassing | 20/20 | 35/36 | 35/36 |
  | zone-N runs using a thought | n/a | 3/18 | 7/29 |
  | Fisher one-sided p | n/a | 0.10 | 0.012 |
  | cell-bootstrap N − P difference | n/a | 0.14 [−0.03, 0.31] | 0.21 [0.04, 0.41] |
  | U1 | holds (1.00) | holds (0.93) | holds (0.88) |
  | U2 | holds (r = 0.78) | holds (r = 0.80) | fails (r = 0.10) |
  | U3 | not evaluable (3 runs) | fails (ρ = 0.24, p = 0.13) | holds (ρ = 0.33, p = 0.04) |

  - **Robustness** (pooled baselines): R1 partial, R2 partial, Phase 1 not
    evaluable.
  - **Sensitivity:** R2 stays supported at P ≥ 0.998, P ≥ 0.9995 and N ≥ 0.985.
    With N ≥ 0.995 it is not evaluable, because only 12 zone-N runs remain.

  Full outputs are in `results_r3/prereg_dryruns/`.
- **Code changes before this commit.**
  - `src/grid.py` gained a `--cells` option that runs only the listed (L, k\*)
    cells. Without the flag, the run list is unchanged: a dry run over
    `results_r2` still lists 360 cells, all done.
  - New files: `src/analyze_r3.py`, `tests/test_analyze_r3.py` (11 synthetic
    tests), and an R3 seed check in `tests/test_sanity.py`.
  - In one synthetic test, a random draw sometimes produced too few zone-P
    exceptions for the "partial" world it was meant to build, so its seed is now
    pinned. The decision rule was not changed.
- **No R3 run has been executed.** Seeds 300–319 have never been used. The fast
  test suite passes: 52 tests, logged in `results_r3/tests_pre_run.log`.
