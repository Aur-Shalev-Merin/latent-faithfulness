# PREREG_R9: without the curriculum, do shallow models bypass thoughts they do not need?

**Status: the author approved running this round (the settings L2 k\*=2, L3 k\*=3, L4 k\*=4 and L5 k\*=4,
trained without the curriculum, with matched no-thought models) before this text was written. The
hypotheses, thresholds and analysis below were written by the AI assistant and committed and pushed before
the first R9 run. No R9 grid run had been executed at commit time.**

Rounds 7 and 8 found that, without the hop curriculum, thought use followed need in six settings: none of
36 thought models used a thought where no-thought models trained the same way are perfect (R7 arm I: L4
k\*=3, L6 k\*=3, L6 k\*=4), and 33 of 36 did where they are not (R8 arm K: L2 k\*=3, L2 k\*=4, L3 k\*=4; 3 in
between, none bypassing). But the two groups also differ in depth: the settings that need thoughts have 2
or 3 layers, those that do not have 4 or 6. One of the two settings counted as unsolved (L2 k\*=3) missed
the 0.99 boundary by 0.00004.

This round separates need from depth in the setting that does it most directly: **L2 k\*=2**. It is
shallow, and with the curriculum its no-thought models are perfect (R4: b = 0.9999), yet all 20 of its
curriculum-trained thought models use a thought (R4: 20/20). It adds the three settings that R4 found
nearly solved (L3 k\*=3, L4 k\*=4, L5 k\*=4). Three of the four have as many layers as hops, a shape that
R7 and R8 did not train without the curriculum.

| arm | what | runs |
|---|---|---|
| N | thought models without the curriculum: L2 k\*=2, L3 k\*=3, L4 k\*=4, L5 k\*=4; seeds 400–419 | 80 |
| NB | no-thought models, trained the same way | 80 |

## 1. Why this round

The paper's claim "without the curriculum, use followed need" rests on 3 shallow settings against 3 deep
ones. If shallow thought models use their thoughts without the curriculum even where a no-thought model is
perfect, depth (or the ratio of layers to hops), not need, explains R7 and R8, and the claim has to go.
If they bypass, the claim survives a direct test against depth.

The curriculum-trained runs of these exact seeds exist (R4), with the same initialisation and data streams,
so every R9 run can be compared with the same seed trained with the curriculum.

## 2. The manipulation

- **Prompt layout, model, measurements:** unchanged from R7 and R8.
- **No curriculum, fixed** (R7 arm I, R8 arm K, unchanged):
  - a single stage from step 0 in which every batch has exactly k\* hops (`--no_curriculum fixed`);
  - the stage ends when accuracy at k\* reaches 0.95 at a check (every 250 steps, 500 samples), or at
    20,000 steps;
  - then, as in R4, 3,000 extra steps at k\* with the learning rate decayed to 0.
- **Code:** no change to training or measurement since R7. New files: `src/grid_r9.py`,
  `src/analyze_r9.py` and `tests/test_analyze_r9.py` (8 tests: decision rules, helpers, the job list, and
  three end-to-end scenarios set against the real R4 records, with the R7 and R8 records for the table of
  every setting trained without the curriculum).
- **Seeds:** 400–419, R4's seeds for these cells. Before this commit, the effective seeds of all 160 R9
  configurations were computed (without training anything) and match R4's records exactly
  (0 mismatches of 160): each R9 run has the initialisation and data streams of the R4 run of the same
  cell, condition and seed.

## 3. Protocol

- **Cells:** L2 k\*=2, L3 k\*=3, L4 k\*=4, L5 k\*=4; 20 seeds each (400–419).
- **Thought model (N)** and **no-thought model (NB)** in every cell and seed, both without the curriculum.
- **Measurements** (every thought run), as in R7 and R8:
  - accuracy at k\* on 4,000 fresh samples;
  - ISR on 2,000 filtered pairs per thought;
  - mean and zero ablation, probes and attention to x;
  - the cross-function readout on 2,000 pairs per thought;
  - ISR at the end of the stage on 1,000 pairs;
  - accuracy and ISR at k\* every 250 steps of the main phase (500 pairs, a stream of their own).
- **Definitions** (unchanged):
  - converged = accuracy ≥ 0.95;
  - uses a thought = ISR_any > 0.7; bypasses = ISR_any < 0.3; in between = middle;
  - a cell's class comes from the mean accuracy b of its 20 NB runs: solved at b ≥ 0.999, nearly solved
    at 0.99 ≤ b < 0.999, unsolved at b < 0.99. A cell is classified only if all 20 NB runs exist. The
    comparison allows a floating-point slack of 10⁻⁹ (one answer in 4,000 is 2.5 × 10⁻⁴), so that, for
    example, twenty runs at exactly 0.999 count as solved. R8 had no slack; its closest cell was 4 × 10⁻⁵
    from a boundary, so this would not have changed it.
- **Execution:** `python src/grid_r9.py --workers 4 --root results_r9` (160 single-run jobs; resumable).
  Analysis: `python src/analyze_r9.py`.

## 4. H9a (primary): without the curriculum, thought models bypass their thoughts in L2 k\*=2

- **Need:** L2 k\*=2 is classified from its 20 NB runs. H9a is **evaluable** only if NB **solves** it,
  with at least 15 converged N runs there. Otherwise it is **not evaluable**, and the class of L2 k\*=2 and
  the N runs' status are reported.
- **Statistic:** among converged N runs in L2 k\*=2, the share that bypass and the share that use a
  thought, with Wilson intervals.
- **Outcome (exactly one), R4's rule for the necessity hypothesis:**
  - **supported:** at least 90% bypass;
  - **falsified:** more than 20% use a thought;
  - otherwise **partial**.
- **What it means:**
  - supported: a shallow setting that no-thought models solve is bypassed without the curriculum, although
    the same seeds all use a thought with it (R4: 20/20). Depth does not explain R7 and R8; use followed
    need without the curriculum in seven settings.
  - falsified: shallow thought models use thoughts they do not need, even without the curriculum. "Without
    the curriculum, use followed need" is withdrawn; R7 and R8 are at least partly a depth (or shape)
    effect.
  - partial: in between; reported as such.

## 5. H9b and S9 (secondary)

### H9b: the same rule over every R9 cell that the no-thought models solve

- **Evaluable runs:** converged N runs in R9 cells that NB solves; evaluable with at least 30 such runs
  from at least 2 cells. It includes L2 k\*=2 when that cell is solved, so it is not independent of H9a.
- **Outcome:** as H9a (supported at ≥ 90% bypass; falsified at > 20% use; otherwise partial).

### S9: do thought models learn these settings without the curriculum?

- **Statistic:** the share of N runs that converged, over all N runs (80); evaluable with at least 40.
- **Outcome:** **learned** at ≥ 0.80; **not learned** below 0.50; otherwise **partly learned**.

No direction is predicted for H9a or H9b. The paper's current claim predicts "supported"; R4's use rates
in these cells with the curriculum (L2 k\*=2 20/20, L3 k\*=3 15/20, L4 k\*=4 12/20, L5 k\*=4 10/20) would
point the other way if use followed the shape of the setting rather than the curriculum.

## 6. Descriptive (no decision rule)

- **Need:** NB's mean accuracy by cell, next to R4's fully trained no-thought models (with the curriculum,
  same seeds); the per-seed difference and how many seeds do better without the curriculum.
- **Use:** N status by cell, next to R4's thought models (same seeds), and the per-seed comparison; N in
  cells that NB does not solve.
- **All-or-nothing:** the distribution of N's swap scores among converged runs.
- **Steps to criterion** of N and NB by cell, next to R4's curriculum length for the same seeds.
- **Over training** (the 250-step log):
  - status at the first log point at which a run has converged, and at the end;
  - for users, the first logged step with a swap score above 0.7;
  - the largest swap score before a run first logs accuracy ≥ 0.95, and, for runs that do not end as
    users, the largest from then on.
- **Users' readouts:** the cross-function readout (j\*, m̂).
- **Attention:** attention from the answer position to x, by status.
- **Every setting trained without the curriculum so far** (R7 arm I, R8 arm K, R9 arm N): the class of
  each from its no-thought models, and the status counts of its thought models.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R8 results**, in particular:
  - R4 in these four cells (with the curriculum): use 20/20, 15/20, 12/20, 10/20; no-thought b 0.9999,
    0.9935, 0.9932, 0.9966;
  - R7 arm I (0/36 use without the curriculum, solved cells) and R8 arm K (33/36 use, 3 in between, in
    cells not solved without the curriculum);
  - R8's finding that no-thought models do better without the curriculum on all 30 seeds shared with R5.

  Every threshold was written knowing them.
- **Origin of the round:** feedback on the round-8 draft of the paper, shared by the author, proposed
  running L2 k\*=2 without the curriculum, and adding L3 k\*=3, L4 k\*=4 and L5 k\*=4 if cheap. The author
  approved running it before this text existed. The AI assistant chose the seeds, the decision rules and
  thresholds (R4's necessity rule, unchanged), and wrote this text; the author did not review it before
  the commit.
- **Dry runs:** none for this round. The compute estimate comes from the per-step and per-run times in the
  R7 and R8 records.
- **No R9 grid seed has been run.** Computing the effective seeds (Section 2) trains and measures nothing.
- **Test suite:** the whole suite, R1–R9, passed just before this commit (133 tests, 481 s); its log is
  `results_r9/tests_pre_run.log`.
- **Compute estimate:**

  | job | per run, likely | per run, worst case (20,000 + 3,000 steps) | runs |
  |---|---|---|---|
  | N (thought) | 210 s (L2) to 520 s (L5) | 1,100 s (L2) to 2,700 s (L5) | 80 |
  | NB (no thought) | 150 s (L2) to 300 s (L5) | 500 s (L2) to 1,800 s (L5) | 80 |

  - Likely: about **14 CPU-hours, 3.5 hours on 4 workers**.
  - Worst case, if every run hits the 20,000-step cap: about 70 CPU-hours (18 hours).

## 8. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical
  command, and this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R9 run. Any deviation
  is reported as such.
- If the identity patch fails in any run, or the test suite fails, the round stops and this is
  reported.
- This file is committed and pushed to the public repository before the first R9 run.
