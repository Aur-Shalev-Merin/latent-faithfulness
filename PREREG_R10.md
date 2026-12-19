# PREREG_R10: does Coconut's own curriculum create use of thoughts that are not needed?

**Status: the author approved a round testing Coconut's language-to-thought curriculum in the toy task, and
authorized committing, pushing and running it without reviewing this text first ("once it's ready push
it, I trust you"). The arms, hypotheses, thresholds and analysis below were written by the AI assistant
and committed and pushed before the first R10 grid run. No R10 grid run had been executed at commit time.**

Our rounds so far trained thoughts with a curriculum over *hops*: stage s adds problems with s hops. That
curriculum created most of the unneeded use we saw (R8, R9: in seven settings that a no-thought model
solves, 77 of 116 seeds use a thought with it, 9 of the same seeds without it). Coconut (Hao et al., 2024)
trains thoughts with a different curriculum, over *reasoning steps*: stage 0 is written chain of thought,
and at stage s the first s written steps are replaced by thoughts. The paper's discussion calls the role of
this curriculum open, and says that Coconut trained with and without its curriculum, from a pretrained
model and from scratch, would test both of our mechanisms at once. This round does that in the toy task.

| arm | what | runs |
|---|---|---|
| C | Coconut's curriculum from random initialisation: L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411 | 36 |
| CD | the same, started from the fully trained R4 no-thought model of the same cell and seed | 36 |
| C9 | the same as C, in R9's cells: L2 k\*=2, L3 k\*=3, L4 k\*=4, L5 k\*=4; seeds 400–419 | 80 |
| ID | no curriculum (R7 arm I's protocol), started from the same no-thought model as CD | 36 |

## 1. Why this round

- **Coconut's curriculum is how latent reasoners are trained in practice.** If it creates use where use is
  not needed, as our hop curriculum does, the hop curriculum's effect is not a quirk of our setup. If it
  does not, the effect is specific to adding hops, and our account of training history has to say which
  curricula create use.
- **The two curricula differ in what exists first.** Under Coconut's curriculum, stage 0 builds a written,
  one-step-per-position route, and every later stage asks a thought to take over one written step. Under
  ours, no written route ever exists. R5 and R7 found that a route which already solves the whole task
  persists. Coconut's stage 0 route solves the task too, but it runs through positions that the thoughts
  later take over, so it is not obvious whether it competes with the thoughts or hands its work to them.
- **The 2 × 2.** C, CD, R7 arm I (no curriculum, random start, 0/36 users) and ID (no curriculum, start
  from the solving no-thought model) cross curriculum (Coconut's or none) with start (random, or a model
  that answers correctly without thoughts, a small stand-in for a pretrained language model). The same
  cells and seeds have also been trained with the hop curriculum (R4: 20/36 users), with the hop mixture
  and no stages (R8 arm M: 5/36) and with the hop curriculum from the solving start (R5 arm D: 2/36).

## 2. The manipulation

- **Coconut's curriculum, at k\* hops.** Every batch has exactly k\* hops (no hop curriculum). At stage
  s = 0, 1, …, k\* the training sequence is

  `prompt (ends with BOT)`, `s thoughts`, `EOT`, `f^(s+1)(x)`, …, `f^(k*)(x)`

  and the model is trained, with cross-entropy averaged over all predicted positions, to predict each
  written node from the position before it and, at the last written node, the answer f^(k\*)(x) (the
  answer repeats the last written step, so the last prediction is a copy). At stage k\* nothing is written:
  the answer is read at EOT, after k\* thoughts, which is exactly the thought model of every earlier round.
  Thoughts are computed as in every round (the final-layer-norm hidden state at the last position, fed
  back as the next input), and gradients flow through them, as in Coconut. No loss is put on the
  thoughts themselves.
- **Stages.** A stage ends when the model's *generated* answer at that stage (thoughts, then greedy
  writing, then the answer) is correct on at least 95% of 500 fresh samples, checked every 250 steps, or
  after 5,000 steps; training stops early at 25,000 steps in all. Then, as in R4–R9, 3,000 extra steps at
  stage k\* with the learning rate decayed to 0. Same optimizer, learning rate, batch size and model as
  every round; one optimizer for the whole run.
- **Differences from Coconut as published:** one thought per replaced step (Coconut's c can be larger);
  stages end on a criterion rather than after a fixed number of epochs; the optimizer is not reset between
  stages; models are trained from scratch (or from our no-thought model), not from a pretrained language
  model; and the "language" is node tokens of the task itself.
- **CD:** C, started from the fully trained R4 no-thought model of the same cell and seed (the models R5
  arm D and R7 arm JD started from). That model answers at EOT directly after the prompt; stage 0 retrains
  the output at EOT to the first hop, so the start's answer at EOT is overwritten as a target, while its
  internal computation may persist.
- **ID:** R7 arm I's protocol (a single stage with every batch at k\* from step 0, ended at 0.95 at k\* or
  at 20,000 steps; 3,000 extra steps; accuracy and ISR at k\* every 250 steps), started from CD's start.
- **Measurement:** unchanged. Use, need and every other measure are taken on the final model (the
  standard thought model), exactly as in R4–R9. ISR at the end of each Coconut stage s ≥ 1 swaps thought j
  (j ≤ s) between two inputs of a filtered pair, lets the model write its remaining steps greedily, and
  scores the answer, on 1,000 pairs; at stage k\* this equals the standard ISR (tested).
- **Code:** `src/model.py` gains `forward_coconut` (teacher-forced stage sequence) and `generate_coconut`
  (greedy writing), and the attention for several new positions after a cache; `src/train.py` gains the
  Coconut path (`--coconut`), which is refused together with any other training option it does not
  support. Every default path is bit-for-bit unchanged: six tiny training configurations hashed with the
  R9 code (commit 46a4bce) before any R10 change reproduce exactly (tested). New files:
  `src/grid_r10.py`, `src/analyze_r10.py`, `tests/test_r10.py` (22 tests: the six hashes; the final
  stage equals the standard forward pass and the standard ISR, and one final-stage training step equals
  one R7-arm-I step; teacher forcing equals full recomputation; generation equals teacher forcing on its
  own tokens; targets; stage order; flag checks; warm start) and `tests/test_analyze_r10.py` (8 tests:
  decision rules, helpers, the job list, and two end-to-end scenarios set against the real R4, R5, R7, R8
  and R9 records).
- **Seeds:** C, C9 and ID use R4's effective seeds for these cells (computed for all 152 C, CD and C9
  configurations without training anything: 0 mismatches with R4's records). C and C9 start from the
  initialisation of the R4 thought model of the same seed; CD and ID from the R4 no-thought model. Data
  streams have R4's seeds but are consumed differently (every batch at k\*).

## 3. Protocol

- **Cells and seeds:** as in the table above.
- **Measurements** (every run), as in R7–R9: accuracy at k\* on 4,000 fresh samples; ISR on 2,000
  filtered pairs per thought; ablations, probes and attention to x; the cross-function readout on 2,000
  pairs per thought; the end-of-curriculum model's accuracy and ISR; for C, CD and C9 the stage log above;
  for ID the 250-step log.
- **Definitions** (unchanged): converged = accuracy ≥ 0.95 at k\*; uses a thought = ISR_any > 0.7;
  bypasses = ISR_any < 0.3; in between = middle.
- **Execution:** `python src/grid_r10.py --workers 4 --root results_r10` (188 single-run jobs; resumable).
  Analysis: `python src/analyze_r10.py`.

## 4. H10a (primary): Coconut's curriculum creates use where thoughts are not needed

- **Evaluable seeds:** the 36 seeds of L4 k\*=3, L6 k\*=3 and L6 k\*=4 at which the C run and the R7 arm I
  run (same seed, no curriculum, random start) both converged; evaluable with at least 30. No-thought
  models solve these cells (R4, R7 arm IB).
- **Statistic:** the share of C runs that use a thought (Wilson interval), and an exact one-sided McNemar
  test of more users in C than in arm I (0/36).
- **Outcome (exactly one), R8's H8b rule:**
  - **creates use:** share ≥ 0.30 and McNemar p < 0.05;
  - **does not create use:** share < 0.10;
  - otherwise **partial**.
- **What it means:** "creates use": Coconut's curriculum, like the hop curriculum, makes thought models
  use thoughts that a matched no-thought model shows they do not need; staged training in general, not
  adding hops in particular, is a source of unneeded use. "Does not": in these settings Coconut's
  curriculum leaves use where need puts it (as no curriculum does); the hop curriculum's effect does not
  carry over to Coconut's.

## 5. Secondary hypotheses

### H10b: under Coconut's curriculum, a start from a no-thought model that solves the task blocks use

- **Evaluable seeds:** seeds at which C and CD both converged; evaluable with at least 30 such seeds
  **and** at least 30% users in C among them (without use in C there is nothing to block). Otherwise not
  evaluable, and the counts are reported.
- **Statistic:** the share of CD users; exact one-sided McNemar test, more users in C than in CD.
- **Outcome:** **route persists** if the CD share ≤ 0.10 and p < 0.05; **route does not persist** if
  the CD share ≥ 0.30 and p ≥ 0.05; otherwise **partial**.
- **What it means:** "route persists": R5 arm D's result (2/36 users) holds under Coconut's curriculum,
  so a pretrained-like start would make Coconut-trained thoughts unused even where the curriculum creates
  use from scratch. "Does not persist": Coconut's stage 0, which retrains the start's output to the first
  hop, removes the start's advantage.

### H10c: the same as H10a in R9's cells

- **Evaluable seeds:** the 80 seeds of L2 k\*=2, L3 k\*=3, L4 k\*=4, L5 k\*=4 at which the C9 run and the
  R9 arm N run (same seed, no curriculum, random start; 9/80 users) both converged; evaluable with at least
  60. R9's no-thought models trained without the curriculum solve all four cells.
- **Outcome:** as H10a (creates use at a C9 share ≥ 0.30 with McNemar p < 0.05 against arm N; does not
  create use below 0.10; otherwise partial).

### S10: thought models learn the task under Coconut's curriculum

- **Statistic:** the share of C, CD and C9 runs that converged (152 runs); evaluable with at least 100.
- **Outcome:** **learned** at ≥ 0.80; **not learned** below 0.50; otherwise **partly learned**.

**Predictions:** none. Two readings of our earlier rounds point in opposite directions. One: each thought
takes over a written step that does one hop, so each thought comes to carry one hop, as the hop
curriculum's thoughts do; that predicts "creates use". The other: from stage 1 on, the position after the
thoughts must produce a later hop, which an L4 or L6 model can compute straight from the prompt, as the
no-thought models do; if that direct computation forms first, it persists and the thoughts are bypassed,
as without any curriculum; that predicts "does not create use".

## 6. Descriptive (no decision rule)

- C, CD and C9 against the same seeds trained with the hop curriculum (R4), the hop mixture (R8 arm M),
  the hop curriculum from the solving start (R5 arm D), and, for CD, the released direct-first route
  (R7 arm JD2); McNemar p in both directions, descriptive only.
- **The 2 × 2:** users in C, CD, R7 arm I and ID among seeds at which all four converged; ID against I and
  CD against ID.
- **Pooled:** C and C9 against no curriculum (R7 arm I and R9 arm N; 116 seeds), and against R4.
- **Over the stages:** stage lengths; whether every stage was mastered; accuracy of written chain of
  thought at stage 0; the number of users at the end of each stage (stage-end ISR); the first stage with
  use against the final status; the end-of-curriculum status against the final status.
- **ID:** steps to criterion; status at the first converged log point against the final status; for
  users, the first logged step with use.
- **Warm starts:** accuracy of the start without and with thoughts, for CD and ID.
- **Users' readouts:** the cross-function readout (j\*, m̂); attention from EOT to x, by status.
- Use by cell for every arm.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R9 results**, in particular, for these cells and seeds: R4 20/36 users (L4 k\*=3, L6
  k\*=3, L6 k\*=4) and 57/80 (R9's cells); R7 arm I 0/36; R8 arm M 5/36; R5 arm D 2/36; R7 arm J (2 against
  35 after both routes were trained to work); R9 arm N 9/80. Every threshold was written knowing them;
  H10a's and H10c's are R8's H8b thresholds, unchanged.
- **Origin of the round:** the author shared feedback on what a pretrained-language-model follow-up would
  cost (Coconut with GPT-2 on ProsQA). The AI assistant recommended this round instead, as the part of
  that question that fits on a CPU, and the author approved it and authorized committing, pushing and
  running it without review. The AI assistant chose the arms (including ID and C9), the decision rules and
  this text.
- **Dry runs** (seed 990, which is in no grid; seed 990 is used for nothing else in R10): C in L4 k\*=3,
  L6 k\*=3 and L6 k\*=4; an R4-protocol no-thought model in L6 k\*=4; and from it, CD and ID in L6 k\*=4. They
  were run for timing and convergence. Every stage of every C dry run reached 0.95 at its first or second
  check, and the finished runs converged. The final log line of the L4 k\*=3 C dry run also printed its swap
  scores (ISR of thought 1: 0.009; mean over thoughts: 0.011, i.e. a bypass), which was seen. By then
  the three Coconut arms, their decision rules and thresholds were already fixed in `src/grid_r10.py` and
  `src/analyze_r10.py` (ID was added afterwards, as a descriptive arm with no decision rule). The other dry
  runs' swap scores were not looked at: their logs were read only with swap scores filtered out, and only
  timing, steps and accuracy were read from their records.
- **No R10 grid seed has been run.** Computing the effective seeds (Section 2) trains and measures
  nothing.
- **Test suite:** the whole suite, R1–R10, passed just before this commit (163 tests, 681 s); its log is
  `results_r10/tests_pre_run.log`.
- **Compute estimate** (from the dry runs: C 445 s in L4 k\*=3, 622 s in L6 k\*=3 and 784 s in L6 k\*=4;
  CD 806 s and ID 676 s in L6 k\*=4; the no-thought start 474 s; C9 scaled from these by depth):

  | arm | per run, likely | runs |
  |---|---|---|
  | C, CD | 450–800 s | 72 |
  | C9 | 220–670 s | 80 |
  | ID | 400–680 s | 36 |

  - Likely: about **28 CPU-hours, 7 hours on 4 workers**.
  - Worst case, if every stage hits its 5,000-step cap: several times that (the 25,000-step cap bounds
    each run at about 28,000 steps).

## 8. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical
  command, and this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R10 run. Any deviation
  is reported as such.
- If the identity patch fails in any run, or the test suite fails, the round stops and this is
  reported.
- This file is committed and pushed to the public repository before the first R10 run.
