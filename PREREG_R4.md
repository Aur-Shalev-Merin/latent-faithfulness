# PREREG_R4: do latent models still use their thoughts once a no-thought model is fully trained?

This file is committed **and pushed to GitHub before any R4 run**, so the push
time is a public record that it came first. Nothing in it changes after the first
R4 run starts. Deviations go in `REPORT_R4.md`.

---

## 1. Why this round

The project's central claim is that a latent model routes its answer through a
thought only when a no-thought model of the same size cannot solve the task.
Every round so far has measured "cannot solve" with a no-thought baseline that
**stops training at the first check where accuracy reaches 0.95**. R3 and the R4
calibration pilots show that this is the wrong yardstick.

1. **Early stops move cells between zones.** One baseline stopping at 0.975 when
   the other 19 seeds score 1.000 moved a cell out of R3's zone P (`REPORT_R3.md`).
2. **Undertrained baselines look like failures.** In the R4 pilots, 18 baselines
   were trained to the end of the curriculum and then 3,000 more steps with the
   learning rate decayed to zero. Every one reached **at least 0.989**. This
   includes cells whose earlier baselines averaged 0.94–0.96 (L4 k\*=4, L3 k\*=3,
   L2 k\*=2), and in those cells 80–93% of latent runs used a thought.
   - So, for these cells, "the no-thought model fails" was mostly "the no-thought
     model had not finished training".
   - The pilots trained baselines only (§7), so they say nothing about thought
     use.
3. **One-hop puzzles are trivial.** Latent models with k\* = 1 have never used
   their thought (0/166 converged runs over four rounds).
4. **Latent models also stop early, and thought use may depend on when they
   stop.** In R3's multi-step cells, runs that used a thought trained on average
   about 200 fewer steps than non-users in the same cell (post hoc).

So the sharp claim has never been tested properly:

> When a fully trained no-thought model of the same size solves a multi-step
> puzzle essentially perfectly, a fully trained latent model bypasses its
> thoughts.

R4 tests it, together with how thought use changes between the old measurement
point and the new one.

## 2. Design

- **Cells.** All multi-step cells (k\* ≥ 2) at L = 2–6 whose baseline mean,
  pooled over Phase 1–R3 with the old yardstick, is ≥ 0.94. That gives 12 cells:

  | L | k\* | pooled earlier baseline mean | earlier share using a thought |
  |---|---|---|---|
  | 2 | 2 | 0.964 | 0.93 |
  | 3 | 2, 3 | 0.998, 0.951 | 0.11, 0.92 |
  | 4 | 2, 3, 4 | 0.999, 0.992, 0.942 | 0.17, 0.24, 0.80 |
  | 5 | 2, 3, 4 | 0.997, 0.986, 0.964 | 0.04, 0.56, 0.80 |
  | 6 | 2, 3, 4 | 0.997, 0.987, 0.975 | 0.11, 0.38, 0.56 |

  - **Why these cells:** they span earlier thought use from rare to nearly
    universal. Harder cells have long curricula and cost much more.
  - **One-hop cells are not run.**
- **Seeds and runs.** **20 seeds per cell (400–419)** and two conditions (no
  thought, and latent), so **480 runs**. Seeding is per cell (`eff_seed` as in
  R1–R3); the values are distinct from every earlier run and from the pilot
  seeds, as `tests/test_sanity.py` checks.
- **Training: the fixed budget (the one change from R1–R3).**
  - Every run trains exactly as in R1–R3 until the curriculum ends.
  - It then trains for exactly **3,000 more steps** at the final stage
    (k ~ Uniform{1..k\*}, same optimizer), with the learning rate decayed
    linearly from 1e-3 to 0, and no early stop.
  - The budget and the decay were fixed by the baselines-only pilots (§7).
- **Two measurement points per run:**
  - **snapshot:** the end-of-curriculum model, exactly what R1–R3 evaluated;
  - **final:** the same run after the extra 3,000 steps.

  Both points are evaluated on the same fresh samples and the same patching
  pairs.
  - No-thought baselines: accuracy at k\* on 4,000 fresh samples, at both points.
  - Latent runs: accuracy, convergence and ISR for every thought, at both points.
    Ablations, probes and attention are measured at the final point only.
- **Everything else is identical to R3:**
  - model, optimizer, curriculum rule;
  - ISR on 2,000 filtered pairs per thought;
  - thresholds 0.7 / 0.3.
- **Execution:** `python src/grid.py --workers 4 --root results_r4 --layers 2 3 4 5 6 --kstars 2 3 4 --seeds $(seq 400 419) --cells 2:2 3:2 3:3 4:2 4:3 4:4 5:2 5:3 5:4 6:2 6:3 6:4 --cell_seeded --extra_steps 3000 --extra_lr_decay`
  - All runs are reported.
  - A run is re-launched only if its process ends without writing its JSON, and
    every re-launch is reported.
- **Compute estimate:** about 43 CPU-hours, roughly 11 hours on 4 workers. This
  is based on R1–R3 per-step times and the pilots.

## 3. Definitions

- **Cell baseline accuracy** `b(L, k*)`: the mean final-point accuracy at k\* of
  the cell's 20 no-thought baselines. The decision rules use R4 baselines only.
  Baseline error is `e = 1 − b`.
- **Converged latent run:** final-point accuracy at k\* ≥ 0.95 on 4,000 fresh
  samples. Only converged runs enter the rules.
- **A run uses a thought** if ISR_any = max_j ISR_j > 0.7, and **bypasses its
  thoughts** if ISR_any < 0.3. Both are measured at the final point unless
  stated otherwise.
- **Zones:**

  | zone | condition |
  |---|---|
  | **P** | b ≥ 0.999 |
  | **N** | 0.99 ≤ b < 0.999 |
  | **B** | b < 0.99 |

## 4. Primary hypothesis H4 and verdict

**H4:** In multi-step puzzles that a fully trained no-thought model of the same
size solves essentially perfectly (zone P), a fully trained latent model bypasses
its thoughts in nearly every run.

| rule | definition |
|---|---|
| **A1** | Among converged final-point latent runs in zone P, the share that bypass their thoughts (ISR_any < 0.3) is **≥ 0.90**. |
| **KA** (falsifier) | Among the same runs, the share that use a thought (ISR_any > 0.7) is **> 0.20**. |

- **Evaluability:** zone P needs at least **40 converged runs from at least 3
  cells**. Otherwise A1, KA and the verdict are **not evaluable**, and that is
  never counted as support.
- **Verdict:**
  - **falsified** if KA is triggered;
  - **supported** if A1 holds;
  - **partial** otherwise.
- **Reported without a decision:**
  - Wilson 95% intervals for every share;
  - zone N and zone B shares;
  - per-cell zone-P shares, with a 95% interval for the pooled zone-P share from
    a bootstrap that resamples whole cells (2,000 resamples, `default_rng(21)`).

## 5. Secondary predictions

Each is reported as holds, fails or not evaluable, except S2, which has three
outcomes. None of them affects the verdict.

- **S1: graded thought use.**
  - Across cells with at least 10 converged latent runs (at least 10 such cells
    are needed), the Spearman ρ between baseline error e and the share using a
    thought (final point) is **> 0**, with **one-sided p < 0.05**.
  - The R3 exploratory analysis found this pattern with the old yardstick.
- **S2: does extra training change thought use?**
  - This uses latent runs converged at both points. It compares "uses a thought"
    at the snapshot with the final point, using an exact McNemar test
    (two-sided).
  - Outcomes:
    - **decrease:** more runs switch from using to bypassing than the reverse,
      with p < 0.05;
    - **increase:** the reverse, with p < 0.05;
    - **no detectable change:** p ≥ 0.05.
  - The switch counts are also reported for each zone and each cell. This is an
    open question.
- **S3: R3's cell pattern replicates under the old protocol.**
  - At the snapshot, across the 8 cells shared with R3, the Pearson r between
    R4's share using a thought and R3's is **≥ 0.5**.
- **S4: R3's training-length hint.**
  - Take mixed cells at the snapshot: cells where at least one converged run uses
    a thought and at least one does not.
  - For each run, compute its curriculum steps minus its cell median.
  - The Spearman ρ between that and snapshot ISR_any is **< 0**, with one-sided
    p < 0.05.
  - Needs at least 20 runs.

## 6. Also reported (no new decisions)

- **Robustness:** A1, KA and the verdict under four alternatives:
  - zones from the cell **median** baseline;
  - zone P at **b ≥ 0.998** and at **b ≥ 0.9995**;
  - thought use measured at the **snapshot** (the old protocol), with the new
    yardstick.
- **Old yardstick, for comparison:** zones from the **snapshot** baselines, with
  thought use at the snapshot. This is R1–R3's protocol, so it shows what R4
  would have concluded without the fix.
- **Descriptive:**
  - a per-cell table: b (mean, median, minimum) at both points, zone, converged
    runs, and counts using and bypassing a thought at both points;
  - each baseline's gain from the extra training;
  - the snapshot → final switch matrix per cell;
  - convergence by L;
  - identity-patch checks;
  - every run listed.
- **The twin baseline is reported descriptively only.** It failed or was
  unsupported in R1–R3.

Implementation: `src/analyze_r4.py`. Decision-rule tests:
`tests/test_analyze_r4.py`. Both are written and tested before the commit.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R3 results**, including R3's exploratory analysis. H4, the cell
  rule, the fixed budget, every threshold and the choice of secondaries were set
  after seeing them.
  - **A1's 0.90 and KA's 0.20** mirror R3's A1 (0.95) and KA (0.10), loosened
    because multi-step cells have never been tested under this claim.
  - **S4** tests a post hoc R3 observation on new data.
- **Two calibration pilots** (`src/pilot_r4.py`, `src/pilot_r4_decay.py`, results
  in `results_r4/pilot*`).
  - **Baselines only.** No latent model was trained, so no thought use was
    observed.
  - **The runs:** 18 baselines.
    - Set A: six of R3's weakest multi-step baselines, re-run with their R3
      seeds. Their end-of-curriculum accuracy reproduced R3 exactly.
    - Set B: three fresh seeds (900–902) in each of four harder cells.
    - None of these seeds is used in R4.
  - **Pilot 1** used a constant learning rate and 5,000 extra steps.
    - Weak baselines in k\*=2 cells reached 1.000 within a few hundred steps.
    - Late training kept fluctuating. For example, L6_k4_baseline_s310 was 0.999
      after 2,000 extra steps and 0.952 after 5,000.
    - Its rule for E was flawed: E = 5,000 qualified trivially, because each run
      was compared with its own value at 5,000. It was not used.
  - **Pilot 2** used 3,000 extra steps with the learning rate decayed to 0. Its
    rule was written in the script and pushed to GitHub (commit `8dbcb6c`) while
    the pilot was running. All three criteria held:
    - every Set-A k\*=2 run ended at 1.000;
    - the median of (final − best constant-learning-rate value up to 3,000 steps)
      was +0.0001;
    - the minimum was −0.0018.
    - Every baseline ended at ≥ 0.9888.
  - The pilots changed the design before this commit:
    - the decayed learning rate;
    - E = 3,000;
    - the move from a graded primary hypothesis to the sharp one. The pilots
      showed that fully trained baselines are near-perfect in most of these
      cells, so the sharp claim can finally be tested on multi-step cells. The
      graded claim moved to S1.
- **Code changes before this commit:**
  - `src/train.py` gained `extra_steps` and `extra_lr_decay`, and keeps the
    end-of-curriculum snapshot. With the defaults nothing changes: re-running
    R3's L4_k2_baseline_s303 and L4_k2_latent_s303 reproduced every recorded
    field exactly.
  - `src/run_cell.py` and `src/grid.py` pass the options through and record the
    snapshot measurements. The grid's dry run lists the 480 R4 runs.
  - New files: `src/analyze_r4.py`, `tests/test_analyze_r4.py` (12 synthetic
    tests of the decision rules), and two tests in `tests/test_sanity.py`. One
    checks that the R4 seeds are distinct from every earlier run and from the
    pilot seeds. The other checks that `extra_steps = 0` leaves training
    unchanged, and that the snapshot equals the end-of-curriculum model.
  - In one synthetic test, a noisy cell's median crossed 0.999 by chance, so the
    test now checks cell membership instead of run counts. The rule itself was
    not changed.
- **Dry runs** of `src/analyze_r4.py` on R2 and R3 data. Earlier rounds have no
  extra training, so each run's single measurement stands in for both points;
  S2 is therefore trivially "no detectable change". These rounds were seen
  before H4 was written, so the dry runs are not evidence. Full outputs are in
  `results_r4/prereg_dryruns/`.

  | | R2 (6 seeds, all 12 cells) | R3 (20 seeds, 8 of the 12 cells) |
  |---|---|---|
  | verdict | not evaluable: zone P has 12 runs from 2 cells (L4k2, L6k2) | not evaluable: no multi-step cell has b ≥ 0.999 |
  | zone N runs using a thought | 7/23 | 16/100 |
  | zone B runs using a thought | 22/34 | 30/59 |
  | S1 | not evaluable (no cell has 10 runs) | not evaluable (8 cells) |
  | S3 | fails (r = 0.30 against R3) | holds trivially (R3 compared with itself) |
  | S4 | holds (ρ = −0.28, p = 0.03, 46 runs) | holds (ρ = −0.35, p < 10⁻⁵, 159 runs) |

  - **Robustness, R3:** zones from the cell median give *partial* (80 zone-P
    runs).
  - **S4 on R3** is the post hoc observation it is meant to test, so it is
    expected to hold there.
  - **S4 on R2** was not looked at before this dry run.
- **The fast test suite passes** before the first R4 run:
  `results_r4/tests_pre_run.log`.
- **No R4 run has been executed.** Seeds 400–419 have never been used.
