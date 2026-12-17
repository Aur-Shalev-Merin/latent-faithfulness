# PREREG_R8: without the curriculum, are thoughts used where they are needed? And which part of the curriculum matters?

**Status: approved by the author; committed and pushed before the first R8 run. No R8 grid run had been executed at commit time.**

Round 7 found that the hop curriculum creates thought use where thoughts are not needed. Trained at k\*
hops from the first step, none of 36 thought models used a thought in three settings that a no-thought
model solves (R7 arm I: 0/36). With the curriculum, the same seeds give 20/36 (R4). This leaves two
questions, which this round addresses.

| arm | question | runs |
|---|---|---|
| K | Without the curriculum, in settings that need thoughts, do thought models learn the task, and do they use their thoughts? | 36 thought (K) + 36 no-thought (KB) |
| M | Is a mixture of 1 to k\* hops from the first step, without stages, enough to produce use where thoughts are not needed? | 36 thought |

## 1. Why this round

- **Need without the curriculum has been tested in one direction only.** R7 showed that without the
  curriculum, thoughts are not used where they are not needed. It did not test settings that need them.
  - If thought models trained without the curriculum learn those settings and use their thoughts there,
    then without the curriculum, use followed need in both directions in these six settings. R4's
    falsification of the necessity hypothesis would then be a property of curriculum training.
  - If they learn those settings without relying on their thoughts, use does not follow need even
    without the curriculum.
  - If they do not learn those settings at all, the curriculum is what makes the thought route
    learnable. Without it, models get neither the unneeded use nor the needed use.
- **R7 removed several things at once.** Arm I had no one- or two-hop examples, no stages, and a shorter
  main phase. Arm M keeps the examples with fewer hops but removes the stages. Every batch draws k from 1
  to k\* from the first step, as in the curriculum's last stage.
  - If M produces use at a rate near R4's, fewer-hop examples are enough, and the order of the stages is
    not needed.
  - If M produces almost none, as in R7 arm I, then fewer-hop examples alone do not produce use. Learning
    the hops in order does.

## 2. The manipulations

- **Prompt layout, model, measurements:** unchanged from R7.
- **No curriculum, fixed** (R7 arm I, unchanged; arm K):
  - a single stage from step 0 in which every batch has exactly k\* hops (`--no_curriculum fixed`);
  - the stage ends when accuracy at k\* reaches 0.95 at a check (every 250 steps, 500 samples) or at
    20,000 steps;
  - then, as in R4, 3,000 extra steps at k\* with the learning rate decayed to 0.
- **No curriculum, mixed hops** (new to a grid, piloted in R7; arm M):
  - a single stage from step 0 in which every batch draws k ~ U{1..k\*} (`--no_curriculum mix`);
  - the stage ends when accuracy at k\* reaches 0.95 at a check, or at 20,000 steps;
  - then 3,000 extra steps on the same mixture with the learning rate decayed to 0. These are R4's extra
    steps, which are also trained on the final stage's mixture.
  - So M differs from R4 only in having no stages before the last one.
- **Code:** no change to training or measurement since R7 (R8 code: commit `e33aef8`).
  - Both flags were added and tested in R7 (`tests/test_r7.py`): every batch has k\* hops under `fixed`;
    k ranges over 1..k\* from step 0 under `mix`; there is one stage, capped by the 20,000-step limit.
  - New files: `src/grid_r8.py`, `src/analyze_r8.py` and `tests/test_analyze_r8.py` (8 tests: decision
    rules, log helpers, the job list, and two end-to-end scenarios set against the real R4, R5 arm E and
    R7 arm I records).

## 3. Protocol

- **Arm K, cells and seeds:** L2 k\*=3, L2 k\*=4 and L3 k\*=4, the cells of R5 arm E; seeds 600–611.
  - Trained with the curriculum (R5 arm E), these cells are unsolved by fully trained no-thought models:
    mean accuracy 0.86, 0.75 and 0.95.
  - In L3 k\*=4, 8 of the 10 R5 no-thought models reached 0.95 at k\*, so a thought model that bypasses its
    thoughts could converge there. In L2 k\*=3 and L2 k\*=4, none did.
  - Seeds 600–609 are R5 arm E's seeds, with the same initialisation and data streams; 610 and 611 are new.
  - Thought model (K) and no-thought model (KB), both without the curriculum (`fixed`).
- **Arm M, cells and seeds:** L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411, as in R4's runs of these
  cells, R5 arm D, R6 and R7, with the same initialisation and data streams.
  - Thought model only, without the curriculum (`mix`).
  - No-thought models solve these cells both with the curriculum (R4) and without it (R7 IB: mean
    accuracy 1.000, 1.000, 0.99996).
- **Measurements** (every thought run), as in R7:
  - accuracy at k\* on 4,000 fresh samples;
  - ISR on 2,000 filtered pairs per thought;
  - mean and zero ablation, probes and attention to x;
  - the cross-function readout on 2,000 pairs per thought;
  - ISR at the end of the stage on 1,000 pairs;
  - accuracy and ISR at k\* every 250 steps of the main phase (500 pairs, a stream of their own).
- **Definitions** (unchanged):
  - converged = accuracy ≥ 0.95;
  - uses a thought = ISR_any > 0.7; bypasses = ISR_any < 0.3; in between = middle;
  - a cell's class comes from its mean no-thought accuracy b: solved at b ≥ 0.999, nearly solved at
    0.99 ≤ b < 0.999, unsolved at b < 0.99.
- **Execution:** `python src/grid_r8.py --workers 4 --root results_r8` (108 single-run jobs; resumable).
  Analysis: `python src/analyze_r8.py`.

## 4. H8a (arm K, primary): without the curriculum, thoughts are used where they are needed

- **Need without the curriculum:** each K cell is classified from its 12 KB runs, trained the same way
  (without the curriculum). A cell is classified only if all 12 exist.
- **Evaluable runs:** converged K runs in cells that KB leaves unsolved. H8a is **evaluable** with at
  least 20 such runs; otherwise it is **not evaluable**, and the reason is reported (see S8).
- **Statistic:** the share of evaluable runs that use a thought, with a Wilson interval.
- **Outcome (exactly one):**
  - **supported:** share ≥ 0.90;
  - **falsified:** share < 0.70;
  - otherwise **partial**.
- **Why these thresholds:**
  - 0.90 is the threshold R5 arm E used with the curriculum, in the same cells and seeds 600–609, where
    30/30 used a thought.
  - Below 0.70, more than three in ten models that learn a task needing thoughts would do it without
    relying on them.
- **What the outcomes would mean, together with R7's S7** (0/36 use where thoughts are not needed):
  - supported: without the curriculum, use followed need in both directions in these six settings. The
    use of thoughts where they are not needed (R4) comes from the curriculum.
  - falsified: even without the curriculum, use does not follow need; models that need thoughts by this
    measure often learn the task without relying on them.
  - partial: in between.

## 5. S8 and H8b (secondary)

### S8 (arm K): do thought models learn these settings without the curriculum?

- **Statistic:** the share of K runs that converged, over all K runs (36). It is evaluable with at
  least 30 runs.
- **Outcome:**
  - **learned:** share ≥ 0.80;
  - **not learned:** share < 0.50;
  - otherwise **partly learned**.
- No direction is predicted. With the curriculum, all 30 R5 arm E thought models converged.
- **What it means:** if the thought models do not learn these settings without the curriculum, the
  curriculum is what makes the thought route learnable here. A not-evaluable H8a is then itself a result.

### H8b (arm M): which part of the curriculum creates use where thoughts are not needed?

- **Evaluable seed:** the M run, the R4 thought run and the R7 arm-I run of the same cell and seed all
  converged. Evaluable with at least 30 such seeds.
- **Statistic:** users in M among evaluable seeds, with a Wilson interval; an exact one-sided McNemar test
  of M against R7 arm I (prediction under "mixture enough": more users in M). Users in R4 and the
  McNemar test of M against R4 are reported, without a decision rule.
- **Outcome (exactly one):**
  - **mixture enough:** share(M) ≥ 0.30 and McNemar p < 0.05 against arm I;
  - **stages needed:** share(M) < 0.10;
  - otherwise **partial**.
- No direction is predicted.
- **Why these thresholds:** with the curriculum, 0.56 of these seeds use a thought (20/36); without it
  and with every batch at k\*, none does. 0.30 is about half of the curriculum's rate. Below 0.10 (at most
  3 of 36) is close to arm I's 0.
- **What it means:**
  - mixture enough: examples with fewer hops, seen from the start, are enough to produce use where
    thoughts are not needed. The order of the stages is not needed.
  - stages needed: they are not enough. Learning the hops in order is what produces this use.

## 6. Descriptive (no decision rule)

- **Arm K:**
  - use by cell;
  - per-seed comparison with R5 arm E (seeds 600–609, the same initialisation and data, with the
    curriculum);
  - KB's mean accuracy by cell, next to R5 arm E's no-thought models;
  - K's use in any cell that KB does not leave unsolved;
  - convergence by cell.
- **Arm M:** use by cell next to R4 and R7 arm I, and the per-seed comparison with R4.
- **Steps to criterion** of K, KB and M, next to the curriculum length of R5 arm E and R4.
- **Over training** (the 250-step log), for K and M:
  - status at the first log point at which a run has converged, and at the end;
  - for users, the first logged step with a swap score above 0.7.
- **Users' readouts:** the cross-function readout (j\*, m̂) of users, by arm.
- **Attention:** attention from the answer position to x, by arm and status.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R7 results**, in particular:
  - R7 arm I (0/36 use without the curriculum) and S7;
  - R4 (20/36 with the curriculum in the M seeds);
  - R5 arm E (30/30 use with the curriculum in the K cells, seeds 600–609, and its no-thought accuracies).

  Every threshold was written knowing them.
- **Origin of the round:** after R7, the AI assistant proposed both questions in its summary of R7's
  limits. The author asked for this preregistration to be drafted. The design (arms K and M, the
  thresholds) was proposed by the AI assistant.
- **Dry runs:**
  - `--no_curriculum mix` was piloted before R7 (seeds 990–991, disclosed in PREREG_R7): thought models
    reached the criterion after 500 (L4 k\*=3) and 1,000 (L6 k\*=4) steps. Their use measures were not
    inspected then or since.
  - For this round, only a timing pilot was run (off-grid seed 990). It ran L2 k\*=4 and L3 k\*=4 thought
    models without the curriculum, capped at 500 main-phase steps with no extra steps, each with and
    without the 250-step ISR log. Stdout was discarded, and only seconds were read from the records. No
    accuracy, convergence or ISR value was read.
- **No R8 grid seed has been run.**
- **Test suite:** the whole suite, R1–R8, passed on the R8 code before this draft was sent
  (125 tests, 529 s). It was rerun just before this commit (125 passed, 539 s); its log is
  `results_r8/tests_pre_run.log`.
- **Compute estimate:**

  | job | per run | runs | total |
  |---|---|---|---|
  | K (thought, `fixed`), worst case (20,000 + 3,000 steps) | 1,200 s (L2 k\*=3), 1,450 s (L2 k\*=4), 1,950 s (L3 k\*=4) | 36 | 15 CPU-h |
  | KB (no thought, `fixed`), worst case | 550 s (L2), 900 s (L3) | 36 | 7 CPU-h |
  | M (thought, `mix`) | 450 s (L4 k\*=3), 600 s (L6 k\*=3), 760 s (L6 k\*=4) | 36 | 6 CPU-h |

  - Worst case: about **28 CPU-hours, 7 hours on 4 workers**.
  - If K and KB reach the criterion about as fast as the curriculum does, about 12 CPU-hours (3 hours).
  - Per-step times come from the timing pilot (0.055 s per step at L2 k\*=4 and 0.077 s at L3 k\*=4, with
    about 1.3 s per ISR log point). Measurement times come from R5 arm E's records. M's times come from
    R7's dry runs.

## 8. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical
  command, and this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R8 run. Any deviation
  is reported as such.
- If the identity patch fails in any run, or the test suite fails, the round stops and this is
  reported.
- This file is committed and pushed to the public repository before the first R8 run.
