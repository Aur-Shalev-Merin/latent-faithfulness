# REPORT_R3: preregistered test of the 0.999 boundary

Preregistration: `PREREG_R3.md` (commit `c9d6874`), committed before any R3 run.
Analysis: `src/analyze_r3.py`, which implements the preregistered rules.
Exploratory follow-ups: `src/explore_r3.py`. No decision depends on them.
All numbers below come from `results_r3/analysis_r3.json` and
`results_r3/exploratory_r3.json`.

## Short version

- **By the preregistered rules, H3 is supported.** No zone-P run used a thought
  (0/40). In zone N, 16/160 did (0.10), and Fisher's one-sided p = 0.024.
- **The support is thin, and confounded.**
  - **A2 passes exactly at its threshold:** 16/160 = 0.100 against a cutoff of
    ≥ 0.10.
  - **Zone P is only 2 cells, and both are one-hop cells** (k\* = 1). One-hop
    latent models have never used their thought in any round: 0/166 converged
    runs, with a highest ISR_any of 0.0075. All 16 zone-N runs that use a thought
    come from multi-hop cells, and no multi-hop cell landed in zone P.
  - **So R3 cannot tell "baseline within 0.001 of perfect" apart from "one-hop
    puzzle".** Taking zones from the cell median instead of the mean (post hoc)
    turns the verdict into *partial*.
- **The exploratory reading:** for multi-hop puzzles, thought use rises steadily
  as the no-thought baseline gets worse. There is no clean cutoff. Even in cells
  whose median baseline is perfect, 5–20% of runs use a thought.

## Verdict

**H3: supported.** A1 and A2 hold, and neither falsifier is triggered.

| rule | result | value |
|---|---|---|
| A1: ≥ 95% of zone-P runs have ISR_any < 0.3 | **holds** | 40/40 = 1.00 [0.91, 1.00] |
| A2: zone-N share with ISR_any > 0.7 is ≥ 0.10 **and** exceeds zone P (Fisher one-sided p < 0.05) | **holds** (exactly at 0.10) | 16/160 = 0.10 [0.06, 0.16] vs 0/40 [0.00, 0.09]; p = 0.024 |
| KA: > 10% of zone-P runs have ISR_any > 0.7 | not triggered | 0/40 |
| KB: zone-N share ≤ zone-P share | not triggered | 0.10 > 0.00 |
| zone B (no prediction): share with ISR_any > 0.7 | reported | 30/59 = 0.51 |

- **Zones** come from R3's own baseline means:
  - P: b ≥ 0.999;
  - N: 0.99 ≤ b < 0.999;
  - B: b < 0.99.
- **Brackets** are Wilson 95% intervals.
- **Converged latent runs:** 259 of 260, split across zones as
  P / N / B = 40 / 160 / 59.
- **Both evaluability minimums were met:** zone P needed ≥ 30 runs and zone N
  ≥ 15.
- **Margins:**
  - **A2:** one fewer zone-N run using a thought (15/160 = 0.094) would have
    failed A2.
  - **Fisher test:** p = 0.024 rests on 40 zone-P runs from just two cells.
- **Zone sizes were not what the prereg expected.** Earlier rounds had 6–7 of
  these cells in P. R3 has 2.
  - **L5 k\*=1 and L6 k\*=1** are in P.
  - **Eight cells** are in N, including the one-hop cells L2, L3 and L4 k\*=1,
    which were in P before.
  - **Why:** with 20 baseline seeds per cell instead of 6, a single weak baseline
    is more likely to turn up, and one is enough to pull a cell's mean below
    0.999. See the exploratory section.

**Cell-cluster bootstrap** (preregistered, descriptive). The N − P difference is
0.10 [0.04, 0.17], from 2 zone-P cells and 8 zone-N cells.
- **What this interval covers:** both zone-P cells have 0 users, so resampling P
  never changes its share. The interval reflects only how much thought use varies
  between N cells.

![cells](results_r3/figures/figR3_1_cells.png)

**Robustness** (preregistered): with zones taken from baselines pooled over
Phase 1, R1, R2 and R3, the verdict is still supported.

| measure | result |
|---|---|
| zone-P runs | 100 |
| A1 | 96/100 = 0.96 |
| zone-P runs using a thought | 4/100 |
| zone-N runs using a thought | 12/100 = 0.12 |
| Fisher one-sided p | 0.033 |

- **Pooled zone P** has five cells: L2k1, L4k1, L5k1, L6k1 and L4k2.
  - **All 4 zone-P users are in L4k2,** the only multi-hop cell in pooled zone P.
    It used a thought in 4/20 runs, a higher share than zone N's multi-hop cells
    (12/80).

**Sensitivity** (preregistered, descriptive):

| zone thresholds | verdict | zone P / N runs | P used | N used | Fisher p |
|---|---|---|---|---|---|
| P ≥ 0.999, N ≥ 0.99 (main) | supported | 40 / 160 | 0.000 | 0.100 | 0.024 |
| P ≥ 0.998 | supported | 120 / 80 | 0.033 | 0.150 | 0.004 |
| P ≥ 0.9995 | supported | 40 / 160 | 0.000 | 0.100 | 0.024 |
| N ≥ 0.985 | supported | 40 / 160 | 0.000 | 0.100 | 0.024 |
| N ≥ 0.995 | **partial** (A2 fails) | 40 / 140 | 0.000 | 0.079 | 0.058 |

## Secondary predictions

| prediction | result | value |
|---|---|---|
| U1: PREREG_R2's Q1 (b ≥ 0.99: bypass share ≥ 0.85), fourth test | **holds** | 178/200 = 0.89 [0.84, 0.93]; K1 not triggered (16/200 use a thought) |
| U2: cell shares match earlier rounds (Pearson r ≥ 0.5) | **holds** | r = 0.95 over 13 cells |
| U3: paired twin predicts thought use in mixed cells (Spearman ρ > 0, one-sided p < 0.05) | **fails** | ρ = 0.05, p = 0.25, n = 159 runs in 8 mixed cells |

**U2: which cells use thoughts is very reproducible.**
- L6 k\*=4, the cell that swung across earlier rounds, gave 12/20 = 0.60, against
  0.50 pooled from earlier rounds.
- The largest moves were L6 k\*=2 and L5 k\*=2:
  - L6 k\*=2 went from 0/15 to 4/20;
  - L5 k\*=2 went from 0/6 to 1/20.

**U3: the twin result is a third non-result.** A latent run's twin baseline (the
no-thought run with the same initialization and data stream) does not predict
whether that latent run uses a thought.

![twin](results_r3/figures/figR3_3_twin.png)

## Exploratory: what drives the zone P vs zone N contrast

Everything in this section was computed after the results were seen
(`src/explore_r3.py`).

**1. One-hop latent models never use their thought.**
- Across all four rounds and every depth L ≥ 2, 0 of 166 converged k\*=1 latent
  runs use a thought. The highest ISR_any among them is 0.0075.
- With a single hop, the answer is one lookup the model can read straight off the
  prompt, so the thought is never needed. These cells say nothing about how
  baseline accuracy relates to thought use.

**2. In R3, zone membership and hop count coincide.** Counts are runs using a
thought out of converged runs:

| R3 zone (cell mean) | k\* = 1 | k\* ≥ 2 |
|---|---|---|
| P | 0/40 | — (no cells) |
| N | 0/60 | 16/100 |
| B | — | 30/59 |

- **Within one-hop cells,** P and N do not differ: 0/40 against 0/60.
- **Within multi-hop cells,** there is no zone-P cell to compare with.
- **So the preregistered contrast measures hop count** as much as it measures the
  baseline boundary.

**3. The one-hop zone-N cells are an artefact of when training stops.**
- **The rule:** training ends at the first check where accuracy reaches 0.95 on
  500 fresh samples.
- **The weak baselines:** L2, L3 and L4 k\*=1 each have exactly one baseline out
  of 20 that stopped at step 250, the first check, with accuracy 0.974–0.976. The
  other 19 baselines score at least 0.9997.
- **The effect:** these single early stops pull each cell's mean to 0.9987–0.9988,
  just under 0.999.
- **Across all R3 baselines:**
  - runs that stopped at step 250 average 0.9991;
  - runs that trained for 1,500 steps or more average below 0.98.
- **What this means for b:** the cell mean mixes "can a no-thought model of this
  size solve the task" with "where did training happen to stop". That
  measurement problem applies to every round.

**4. Zones from the cell median give *partial*.** The rules are otherwise
unchanged.
- **Zone P** grows to 9 cells (180 runs), including the multi-hop cells L3k2,
  L4k2, L5k2 and L6k2. All four have median baseline ≥ 0.9997.
  - Those four cells have 11 runs using a thought: 2, 4, 1 and 4 out of 20.
- **A1 fails:** 164/180 = 0.91 bypass, against the 0.95 threshold.
- **A2 holds:** 16/40 zone-N runs use a thought, Fisher p < 0.001.

![exploratory](results_r3/figures/figR3_4_exploratory.png)

**5. In multi-hop cells, thought use is graded.** Runs using a thought, all four
rounds, the 13 R3 cells, with each round's own cell means:

| cell baseline mean | Phase 1 | R1 | R2 | R3 | all |
|---|---|---|---|---|---|
| b ≥ 0.999 | 0/8 | 1/18 | 1/12 | — | 2/38 (0.05) |
| 0.99 ≤ b < 0.999 | — | 3/12 | 7/23 | 16/100 | 26/135 (0.19) |
| b < 0.99 | 5/9 | 4/6 | 2/11 | 30/59 | 41/85 (0.48) |

- **Within R3's 8 multi-hop cells,** the cell baseline mean and the share using a
  thought have Spearman ρ = −0.78 (two-sided p = 0.02).
- **Two-way split in R3:** cells below 0.99 have 30/59 runs using a thought;
  cells at or above 0.99 have 16/100. One-sided Fisher p < 10⁻⁵.

**6. The earlier H2 result also leaned on one-hop cells.** This applies
PREREG_R2's Q1 rule (b ≥ 0.99: share of runs bypassing their thoughts ≥ 0.85) to
every round:

| | Phase 1 | R1 | R2 | R3 | all |
|---|---|---|---|---|---|
| all cells | 20/20 | 50/54 | 57/65 | 178/200 | 305/339 = 0.90 |
| k\* ≥ 2 only | 8/8 | 26/30 | 27/35 | 78/100 | 139/173 = **0.80** |

- **Without the one-hop cells,** the near-perfect-baseline zone bypasses its
  thoughts in about 80% of runs. That is below the 0.85 that H2 required.

## Runs, convergence, checks

| item | result |
|---|---|
| runs | 520 = 260 baseline + 260 latent; 13 cells × 20 seeds (300–319) |
| failed runs / re-launches | 0 / 0 |
| seeds | every `eff_seed` matches `1_000_003·seed + 10_007·L + 101·k* + 7`; 260 distinct |
| compute | 8.9 CPU-hours; 137 min of grid time on 4 workers (prereg estimate: 10–11 CPU-hours, about 3 h) |
| latent runs converged | **259/260** (L2 20/20, L3 40/40, L4 60/60, L5 60/60, L6 79/80) |
| identity patch | bitwise exact in every latent run (max diff 0.0) |

- **The non-converged run** is L6_k3_latent_s300 (0.947). It is excluded from
  every rule.
- **Zone-P runs using a thought or between thresholds:** none.
- **Mean ISR_any by seed** ranges from 0.001 (seed 302) to 0.46 (seed 303).
  - Each seed contributes 13 runs, one per cell, and only 8 cells are mixed. With
    so few runs per seed, a range this wide is consistent with chance. No test
    was preregistered for it.
- **Tests:** 52 tests passed before the grid (`results_r3/tests_pre_run.log`). The
  full fast suite (52 tests) passed again after the figure fix below
  (`results_r3/tests_post_run.log`).

![runs](results_r3/figures/figR3_2_runs.png)

## Deviations from PREREG_R3

- **No decision rule, threshold, metric, seed or run was changed or dropped.**
- **There were no re-launches.**
- **Figures, after first viewing:**
  - in figR3_1, cells whose points coincide now share one label, because
    "L2k1, L3k1, L4k1" printed on top of each other;
  - in figR3_3, the statistics box moved off a data point.

  `analysis_r3.json`, `analysis_r3.md`, `summary.csv` and `cells.csv` are
  byte-identical before and after this change.
- **Written after seeing the results:** `src/explore_r3.py` and figure R3-4,
  labelled exploratory throughout.
- **An unanticipated design weakness.** The prereg expected 6–7 cells in zone P.
  - I did not anticipate that raising the seed count from 6 to 20 would push
    most cells below 0.999. One early-stopped baseline is enough to do it.
  - **The warning sign was already there:** R2's L3 k\*=1 had a mean of 0.9923,
    mainly because of one seed at 0.957. The design did not account for it.

## What this means for the project

1. **H3 passed its preregistered test, but the test did not do what it was
   designed to do.** The contrast between zones P and N ended up as a contrast
   between one-hop and multi-hop puzzles. R3 therefore gives no evidence for or
   against a 0.999 boundary in multi-hop puzzles, which are the case that matters.
2. **One-hop puzzles are a trivial case.** Their latent models never use the
   thought (0/166 over four rounds). They should be reported separately, not
   counted as support for the baseline-margin idea.
3. **For multi-hop puzzles, the picture is graded rather than a threshold.**
   - Thought use goes from about 5% at b ≥ 0.999 (only 38 runs, from earlier
     rounds), to about 19% at 0.99–0.999, to about 48% below 0.99.
   - The R2 claim "an essentially perfect baseline means bypass", read as ≥ 85%,
     does not hold for multi-hop cells (about 80%). The direction does hold.
4. **Which cells use thoughts is very reproducible** (U2, r = 0.95). **Which runs
   within a cell do so is not predicted by anything measured,** including the
   twin baseline, now failed or unsupported in three rounds.
5. **"How well can the no-thought model do?" needs a better measure.** The
   current one is the cell mean of baselines that stop training at the first
   0.95 check. Better options:
   - train baselines to a fixed budget or to a plateau;
   - or use a statistic that one early stop cannot move.

   A next round that wants to test a sharp boundary should do that first, and
   should test it only on multi-hop cells.

## Setup

- torch 2.15.0+cu132, run on the CPU; Python 3.13.18; 1 thread per run.
- The training code is unchanged since R1.
- Reproduce with:
  1. `python src/grid.py --workers 4 --root results_r3 --layers 2 3 4 5 6 --seeds $(seq 300 319) --cells 2:1 3:1 3:2 4:1 4:2 4:3 5:1 5:2 5:3 6:1 6:2 6:3 6:4 --cell_seeded`
  2. `python src/analyze_r3.py`
  3. `python src/explore_r3.py`
