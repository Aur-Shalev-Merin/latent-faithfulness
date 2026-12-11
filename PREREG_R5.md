# PREREG_R5: what decides whether a latent model uses its thoughts, and what the thoughts hold

**Status: approved by the author; committed and pushed before the first R5 run. No R5 run had been executed at commit time.**

Round 4 falsified the necessity hypothesis: when a no-thought model of the same size is
fully trained, it solves 9 of 12 multi-hop cells essentially perfectly, yet 41% of latent
runs in those cells still depend on a thought. R4 and the outside review of the paper draft
left five open questions. R5 asks each of them in its own arm, with its own preregistered
decision rule. There is no single round-level verdict.

| arm | question | runs |
|---|---|---|
| A | Is use decided by the initialisation, by the order of the training data, or by both? | 75 |
| B | Does use survive a much stronger push than R4's 3,000 decayed steps? | 16 |
| C | When during the curriculum is use decided? (measured inside A, B, D, E) | 0 extra |
| D | Does a model that already solves the task without thoughts still come to use them? | 36 |
| E | Where a fully trained no-thought model fails, do latent models always use their thoughts? | 60 |
| F | When a thought is used, is it read as the start node or as a computed node? | 0 training (240 saved R4 models) |

## 1. Why this round

- **A and C: the seed-level split.** In R4, runs that differ only in their seed split into users
  and bypassers in 11 of 12 cells. The seed sets both the initialisation and the order of the
  training data. "Fixed at initialisation" and "decided by early data" are different claims.
  - One-hop latent models never used their thought (0/166, Phase 1–R3).
  - So every multi-hop run presumably leaves curriculum stage 1 as a bypasser, and the split
    happens later. When exactly has never been measured.
- **B: stability.** R4's S2 found that 3,000 more steps, with the learning rate decayed to zero,
  changed binary use in 1 of 235 runs.
  - That push is gentle. Surviving it shows stability, not when use was decided.
  - Post hoc, the runs with intermediate scores drifted toward use: 19 of 23 rose. Nothing
    has tested a stronger push.
- **D: a replacement for necessity.**
  - Fine-tuned language models often bypass their latent thoughts. From-scratch models often
    use them.
  - R4 rules out necessity as the explanation. A candidate is that whichever route exists
    first persists.
  - A pretrained model can already answer from the prompt before thoughts are added.
  - Testable form: start the latent training from a no-thought model that already solves the
    task.
- **E: the missing contrast.** R4 has no cell where a fully trained no-thought model fails.
  - It shows "not needed, often used" but never "needed, always used".
  - Earlier rounds had three such cells (L2 k\*=3, L2 k\*=4, L3 k\*=4): latent use 15/15,
    15/15 and 14/15, with baselines at 0.69–0.89.
  - Those baselines were early-stopped, which is the artifact R4 exposed.
- **F: what a used thought holds.** The interchange test patches thought j from input B
  (same function f, start node x_B) into input A.
  - A thought holding x_B, f(x_B) or f^j(x_B) all give the answer f^k(x_B). So ISR cannot
    tell whether the thought carries computation or only a copy of the start node.
  - Probes (post hoc, R4) find f(x) linearly decodable from the most-used thought in 106 of
    110 users. Probes show presence, not what the model reads.
  - A cross-function interchange can tell.

## 2. Shared protocol and definitions

- **Model, task, optimiser, curriculum, evaluation:** identical to R4. Pre-LN, d = 64, 4 heads,
  N = 10, AdamW at 1e-3, adaptive curriculum (advance at 0.95 on 500 samples every 250 steps,
  caps 5,000 per stage and 20,000 in total). Per-cell seeding (`--cell_seeded`).
- **Converged latent run:** accuracy at k\* ≥ 0.95 on 4,000 fresh samples.
- **Uses a thought:** ISR_any = max_j ISR_j > 0.7. **Bypasses:** ISR_any < 0.3. In between:
  **middle**. ISR is on 2,000 filtered pairs per thought, exactly as in R4.
- **Classified run:** a converged run that uses or bypasses (not middle).
- **New measurements.** They use their own random streams and never touch the training
  streams. A test checks that training is bit-for-bit unchanged with them on.
  - **Stage-end ISR (arm C):** at the end of every curriculum stage k_max, ISR_j at k = k_max
    for every thought j ≤ k_max, on 1,000 pairs (stream `stage_isr`). Latent runs only.
  - **Cross-function interchange (arm F, also recorded in every R5 latent run):**
    - Sample A = (f_A, x_A) and B = (f_B, x_B) with independent functions.
    - Run B and record thought j. Run A with thought j replaced; later thoughts are recomputed.
    - If the patched thought is read as the node after m hops, f_B^m(x_B), the answer is
      c_m = f_A^(k−m)(f_B^m(x_B)), for m = 0..k. If the thought is ignored, the answer is
      A's own f_A^k(x_A).
    - Pairs are kept only if all k + 2 of these answers differ. Acceptance is about 34%, 12%
      and 3.5% at k = 2, 3, 4.
    - Outcomes are the share of pairs giving each c_m, A's answer, or anything else, on 2,000
      pairs per thought (stream `cross`).
    - **m̂** is the m whose share is ≥ 0.5; if no share reaches 0.5, the run is
      **unclassified**.
    - The share of pairs on which the unpatched model answers both A and B correctly is also
      recorded.
- **Zones (arm E):** as in R4, from the mean final-point accuracy b of the cell's 10 no-thought
  baselines: P (b ≥ 0.999), N (0.99 ≤ b < 0.999), B (b < 0.99).
- **Seeds.** Arm A uses 500–504. Arm E uses 600–609. None of these has been used in any
  earlier round or dry run. Arms B and D reuse R4 seeds on purpose (below).
- **Execution:** `python src/grid_r5.py --workers 4 --root results_r5` (all arms, one pool,
  longest jobs first, resumable). Analysis: `python src/analyze_r5.py`.
- **Multiplicity:** each arm answers its own question and is reported on its own. There is
  no correction across arms, and no arm's result is promoted to a round-level verdict.

## 3. Arm A: initialisation versus data order (H5a)

- **Cells:** L4 k\*=3, L6 k\*=3, L6 k\*=4. All three are zone P in R4, with R4 final use
  shares of 0.35, 0.45 and 0.55, the cells closest to an even split.
- **Runs:**
  - latent only;
  - init seeds 500–504 × data seeds 500–504 = 25 per cell, **75 runs**;
  - the initialisation follows `init_eff = 1,000,003·i + 10,007·L + 101·k* + 7`;
  - training data, curriculum checks and all measurements follow the same formula with the
    data seed d;
  - a run with i = d is an ordinary run with seed d.
- **Measured at the end of the curriculum** (no extra steps). In R4, binary use changed after
  the curriculum in 1 of 235 runs. This halves the cost.
- **Statistic:**
  - In each cell, form the 5 × 5 matrix of classified runs: 1 = uses, 0 = bypasses, empty
    otherwise.
  - η²_init is the between-row (init seed) sum of squares divided by the total, summed over
    cells before dividing. η²_data is the same with columns (data seed).
  - Each is a one-way decomposition over the classified entries. On a full 5 × 5 cell with
    no effect, each is about 4/24 = 0.17.
- **Test:** permutation, 10,000 resamples, `numpy.random.default_rng(51)`.
  - For init, permute the classified entries within each data-seed column. This keeps the
    data margins and breaks the init link.
  - For data, permute within each init-seed row.
  - One-sided p = (1 + #{permuted ≥ observed}) / 10,001.
- **Evaluable:** at least 55 classified runs, and at least 2 cells with at least 17 each.
  Otherwise **not evaluable**.
- **Outcome (exactly one):**
  - **initialisation decides:** p_init < 0.01, η²_init ≥ 0.5 and η²_data < 0.25;
  - **data order decides:** the same with init and data swapped;
  - **both matter:** p_init < 0.01 and p_data < 0.01, and neither of the above;
  - **neither alone:** p_init ≥ 0.05 and p_data ≥ 0.05. Use depends on the specific
    combination, or is effectively chaotic;
  - otherwise **partial**: name the factor with the smaller p, and say it matters but does
    not decide.
- **No directional prediction is made.** Every outcome is reportable. They mean different
  things for the "early race" picture:
  - initialisation deciding points to a lottery-ticket-like predisposition;
  - data order deciding points to early batches tipping the race.
- **S5 (secondary):** within arm A, users finish the curriculum in fewer steps than bypassers.
  Steps are taken relative to the cell median. One-sided Mann–Whitney p < 0.05 means it
  holds. (Replicates R4's S4.)
- **Descriptive:** row and column use shares per cell; whether curriculum length follows init
  or data; the cross-function readouts of arm-A users.

## 4. Arm B: a much stronger push (H5b)

- **Runs:**
  - R4 latent runs in L4 k\*=3 (zone P) and L4 k\*=4 (zone N);
  - per cell, the 4 lowest seeds that used a thought at both R4 measurement points
    (ISR_any > 0.7, converged at both);
  - and the 4 lowest that bypassed at both (< 0.3);
  - the rule is in `grid_r5.b_seeds`;
  - **16 runs**:

    | cell | users | bypassers |
    |---|---|---|
    | L4 k\*=3 | 400, 403, 408, 409 | 402, 404, 405, 407 |
    | L4 k\*=4 | 401, 402, 403, 404 | 400, 406, 407, 411 |

- **Training:**
  - each run replays its R4 curriculum exactly, with the same seed;
  - its end-of-curriculum measurement must equal R4's snapshot bit for bit, which also checks
    determinism (it did for L4 k\*=3 seed 400, Section 9);
  - then **12,000 extra steps at a constant learning rate of 1e-3**, with no decay and no
    early stop;
  - that is 4 times as many steps as R4 at twice R4's mean learning rate, so 8 times the
    summed learning rate;
  - accuracy and ISR at k\* (2,000 pairs) every 3,000 extra steps, on the same pairs each time;
  - the full R4 measurement at the end.
- **Primary count:**
  - runs whose status at the end (use, middle, bypass or not converged) differs from their
    status at the end of the curriculum;
  - **settled:** ≤ 2 of 16 change;
  - **not settled:** ≥ 5 of 16 change;
  - otherwise **partly settled**;
  - **evaluable** with at least 12 runs.
- **Descriptive:**
  - ISR_any trajectories at 0, 3k, 6k, 9k, 12k;
  - direction of the continuous change (Wilcoxon), separately for users and bypassers;
  - accuracy;
  - how many runs reproduced R4's snapshot exactly.

## 5. Arm C: when use is decided (H5c)

Primary data: the 75 arm-A runs, which have k\* = 3 or 4. Arms B, D and E are reported
descriptively.

- **C1, stage 1:**
  - among runs whose stage 1 was mastered, the share bypassing at its end (ISR_1 at k = 1
    < 0.3);
  - **holds** at ≥ 0.90, **fails** below 0.75, otherwise **inconclusive**;
  - evaluable with at least 50 runs;
  - expected from 0/166 one-hop users.
- **C2, stage 2:**
  - among converged runs whose stage 2 was mastered and that are classified at both points,
    the share whose status at the end of stage 2 (ISR_any at k = 2) equals their status at
    the end of the curriculum;
  - **split by stage 2** at ≥ 0.85, **split later** below 0.70, otherwise **inconclusive**;
  - evaluable with at least 40 runs.
  - This tests the reviewer's suggestion that the split happens at the transition from one
    hop to two.
  - The R4 hint that bypassers in four-hop cells still learned faster than the baselines
    (median ratio 0.73) is compatible with some runs using a thought early and dropping it
    later. That would show up as "split later".
- **Descriptive:**
  - the full table of stage-2 → end transitions;
  - stage-by-stage status counts in arms B, D and E.

## 6. Arm D: start from a solved no-thought model (H5d)

- **Cells and seeds:** L4 k\*=3, L6 k\*=3, L6 k\*=4, seeds 400–411, **36 runs**.
- **Initialisation:** the fully trained R4 no-thought model of the same cell and seed (its
  saved final weights), with a fresh optimiser.
- **Protocol:**
  - exactly R4's latent protocol: adaptive curriculum from stage 1 with T = k thoughts, then
    3,000 extra steps with the learning rate decayed to 0;
  - measured at the final point;
  - the data streams equal those of the R4 latent run with the same seed.
- **Comparison:**
  - the R4 latent run of the same cell and seed, at the same final point;
  - in R4 these 36 runs include 20 users;
  - pairs are compared with an exact one-sided McNemar test, the prediction being fewer users
    with the warm start.
- **Prediction** (from "whichever route exists first persists"): warm-started runs bypass
  their thoughts.
  - **supported:** at most 10% of converged warm runs use a thought, and McNemar p < 0.05;
  - **falsified:** at least 30% use a thought;
  - otherwise **partial**;
  - evaluable with at least 30 converged warm runs.
- **Note:** inserting thoughts breaks a trained no-thought model at first.
  - In 8 R4 baseline checkpoints inspected before this draft (Section 9), accuracy at k\* with
    T = k thoughts was 0.21–0.92, against 0.99–1.00 without thoughts.
  - So the warm model has to adapt; bypassing is not handed to it.
- **Descriptive:**
  - end-of-curriculum use;
  - curriculum length;
  - accuracy of the loaded model before training, with and without thoughts;
  - stage-end ISR.

## 7. Arm E: cells where thoughts are needed at full budget (H5e)

- **Cells:** L2 k\*=3, L2 k\*=4, L3 k\*=4.
- **Runs:** seeds 600–609, both conditions, **60 runs**.
- **Protocol:** exactly R4's (curriculum, then 3,000 extra steps with decayed learning rate,
  measured at the final point). Zones come from the final baseline mean, as in R4.
- **Prediction:**
  - in zone-B cells (fully trained baseline below 0.99), latent runs use a thought;
  - **holds** if the pooled share of converged latent runs using a thought is ≥ 0.90;
  - **fails** below 0.70;
  - otherwise **inconclusive**;
  - evaluable with at least 15 converged latent runs in zone-B cells.
- **If a cell is not zone B**, its baselines solved it once fully trained. It is reported
  descriptively with its zone and does not enter H5e. If no cell is zone B, H5e is **not
  evaluable**, and that itself is reported as a finding about these cells.

## 8. Arm F: what a used thought is read as (H5f)

- **Models:** all 240 saved R4 final latent models. No training.
- **Reload check:** each reloaded model must reproduce its stored R4 accuracy at k\* exactly
  (same stream). Any mismatch is reported.
- **Measurement:**
  - the cross-function interchange (Section 2) at every thought, 2,000 pairs each;
  - for each R4 user (converged, ISR_any > 0.7), j\* is its thought with the highest
    same-function ISR (ties: the lowest j);
  - classify its m̂ at j\* as **computed node** (m̂ ≥ 1), **start node** (m̂ = 0) or
    **unclassified**.
- **Prediction:** used thoughts carry computed nodes.
  - **holds** if computed-node runs are ≥ 80% of users (unclassified count in the
    denominator);
  - **falsified** if start-node runs are ≥ 50%;
  - otherwise **inconclusive**;
  - evaluable with at least 40 users.
- **Sensitivity:** the verdict is also reported without cell L4 k\*=3, whose readouts were
  partly seen (Section 9).
- **Descriptive:**
  - the table of j\* by m̂ (hops per thought);
  - the share of A's own answer for bypassers;
  - agreement between m̂ and the probe-decodable hops;
  - the zone-P subset;
  - clean accuracy on the selected pairs;
  - the same readouts for every R5 latent run.

## 9. Disclosure: what had been seen before this commit

- **All Phase 1–R4 results.** This includes R4's exploratory analyses and a second post hoc
  addendum added after an outside review (by another AI model) of the paper draft. That
  addendum covers continuous drift, the curriculum length of users against bypassers, A-share
  in bypassers, and probe content.
  - Arm B's direction of drift, arm C's stage-1 prediction and arm F's prediction were written
    knowing these.
- **The review itself**, which proposed arms A, C (stage boundaries), D, E and F.
- **Earlier-round hard cells:** the counts quoted in Section 1 (latent use 44/45, early-stopped
  baselines 0.69–0.89) were looked up while drafting.
- **Warm-start inspection:** accuracy at k\* of 8 R4 baseline checkpoints with thoughts inserted
  and no training (L4 k\*=3, L6 k\*=3, L6 k\*=4, L4 k\*=4; seeds 400 and 401). Six of these are
  arm-D starting points. Only accuracy was measured.
- **Arm F, partly seen:**
  - A timing run of `src/cross_r4.py` on cell L4 k\*=3 printed m̂ for 5 R4 models before it was
    stopped. That was not intended; the script prints readouts.
  - Users s400 and s403: thought 1 read as m = 2. User s401: thought 3 read as m = 2.
  - Bypassers s402 and s404: unclassified at every thought.
  - Hence the sensitivity analysis without L4 k\*=3.
- **Aborted dry runs on grid seeds:** a warm-start run (L6 k\*=3, seed 400) and an arm-A run
  (L6 k\*=4, data 500, init 503) were started and stopped before finishing, once it was
  noticed that they used grid seeds.
  - Neither wrote a result.
  - The warm-start log showed one line of accuracies at the end of stage 1 (no ISR).
- **Dry runs off the grid** (seeds 590/593, and a warm start from the R4 L5 k\*=4 baseline,
  a cell not in arm D):
  - one of each job type;
  - only timing, the presence of the new fields and convergence were inspected, not ISR;
  - the warm-start dry run reached the end of its curriculum after the minimum 250 steps per
    stage but was not converged at that point (accuracy < 0.95 on 4,000 samples);
  - that is why arm D uses R4's full protocol and is compared at the final point.
- **Determinism:** a rerun of R4's L4 k\*=3 latent seed 400 with the R5 code reproduced every
  stored value bit for bit (curriculum log, snapshot and final ISR, ablations, probes,
  attention). Only wall-clock times and the new config fields differ.
- **Code changes before this commit:**
  - `src/train.py`: `init_seed`, `warm_start`, stage-end and extra-step ISR logging, new
    streams;
  - `src/task.py` and `src/metrics.py`: cross-function pairs and `isr_cross`;
  - `src/run_cell.py`: CLI flags and measurement streams from `data_eff`, identical to
    `eff_seed` unless split;
  - new `src/cross_r4.py`, `src/grid_r5.py`, `src/analyze_r5.py`;
  - new `tests/test_r5.py` and `tests/test_analyze_r5.py`. These cover: defaults identical to
    R4, logging not changing training, init split, warm start, cross candidates by brute
    force, and stub models whose content is known (the cross readout recovers it, while
    same-function ISR cannot tell "copy" from "hop"). They also cover every decision rule on
    synthetic data, and an end-to-end run of the analysis on fake R5 outputs.
- **Test suite:**
  - 76 tests passed on the R5 code (R1–R4 tests plus `test_r5.py`);
  - `test_analyze_r5.py` (7 tests) passes on its own;
  - the whole suite, 83 tests, was rerun just before this commit: 83 passed
    (`results_r5/tests_pre_run.log`).
- **Compute estimate:** about **23 CPU-hours, roughly 6 hours on 4 workers.** Per-job times
  come from the off-grid dry runs and R4 timings, under similar load:

  | arm | jobs | per job | total |
  |---|---|---|---|
  | A | 75 | 150–350 s | 5.0 CPU-h |
  | B | 16 | about 1,450 s | 6.4 CPU-h |
  | D | 36 | 470–620 s | 5.6 CPU-h |
  | E | 60 | 200–500 s | 5.6 CPU-h |
  | F | 12 | about 140 s per cell (7 s per model) | 0.5 CPU-h |
- **Not yet run:** every arm. Seeds 500–504 and 600–609 have never been used.

## 10. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure (container
  restart), with the identical command; this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R5 run. Any
  deviation is reported as such.
- If the identity patch fails in any latent run, or the test suite fails, the round stops and
  this is reported.
- This file is committed and pushed to the public repository before the first R5 run.
