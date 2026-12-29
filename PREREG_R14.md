# PREREG_R14: does GPT-2 keep using its thoughts once it is no longer forced to?

**Status: APPROVED by the author on 2026-12-29, and committed and pushed before any round 14 run, the smoke run included.
Nothing had been trained at approval. The AI assistant wrote the design, the code and this text at the author's request.**

In rounds 6 and 7, small models that first learned to answer *through* their thoughts kept using them after the direct
route was opened (36 of 36 and 35 of 36 seeds). Round 12 was meant to test this in GPT-2, but GPT-2 never learned the
forced task. An exploration has since found a recipe that taught it, in one run (`EXPLORE_FORCED.md`, recipe 2). This
round uses that recipe, unchanged, to run the test.

| arm | phase 1 | phase 2 (20 epochs, the same for both) | runs |
|---|---|---|---|
| **F** forced first | recipe 2: the name asked about is hidden from everything after the first thought | 5 thoughts, nothing hidden | 16 |
| **O** open | the same stages and epochs as the F run with the same seed, nothing hidden | 5 thoughts, nothing hidden | one per F run that learned the task |

Seeds 1400–1415. Pairs share the starting weights, the problems, their order and the length of every stage. They differ only
in whether the name was hidden in phase 1.

**This is the last experiment for the current paper. Its result goes in, whatever it is.**

## 1. Task, model and measures: round 12's, unchanged

- **Task:** `src/r12_data.py`, level A. Every graph is asked about two people with opposite answers, so a rule that ignores the
  name is right half the time. Problems are new in every epoch (8,960 graphs, 17,920 questions).
- **Model and training:** pretrained GPT-2 small, AdamW re-created every epoch, learning rate 1e-4, weight decay 0.01,
  batch 128.
- **The block:** the name, everything after it and `<start>` are hidden from every later position. Who is asked about can reach
  the answer only through the thoughts. The facts and the two options stay visible.
- **Final test set:** 1,000 graphs (2,000 questions), used only at the end of training.
- **Use:** the swap test. Thought j is replaced by its twin's, and we count how often the answer follows (ISR). A model
  **uses a thought** if ISR_any > 0.7 and **bypasses** if ISR_any < 0.3.
- **Also measured, as in round 12:** accuracy with the thoughts removed or replaced by their mean, the node swap (does a thought
  carry a step, or only the name or the answer?), longer problems, the logit-lens readout, and the identity check.

## 2. The recipe (phase 1 of F)

- Stage k (0 to 5): the first k written steps are replaced by k thoughts. The name is hidden from stage 1 on.
- **Ramp:** in stage 1, 10% of the examples hide the name in the first epoch, rising to 100% in the tenth.
- **A stage ends** when accuracy reaches 0.90 with the name hidden, on 500 questions that are neither training problems nor
  the final test set. In stage 1 this counts only from the tenth epoch on.
- **Caps:** 15 epochs per stage, 25 in stage 1. A run that hits a cap is **stuck**: it ends there, is reported, and has no
  O partner.
- **Phase 2:** 20 epochs with nothing hidden; the learning rate is constant for 10, then decays linearly to 0.

O repeats the stage lengths of its F partner because otherwise it would learn faster, move on sooner and train for fewer
epochs.

## 3. Order of the work, and the gate

1. A smoke run: a few minutes on one GPU, seed 994, both arms at toy size. It stores timings, losses and toy accuracies,
   but of the final measures only their names. It can only reveal errors in the code. Any fix is committed before step 2.
2. All 16 F runs, to the end of phase 2.
3. **Gate:** if at least 8 F runs learned the task, O runs for those seeds. Otherwise the round stops, no hypothesis is
   evaluated, and the paper is posted without this test. No other recipe is tried.
4. The gate reads only whether runs learned the task, and the identity check. The use measures are opened, by
   `src/analyze_r14.py`, after the last O run. The script refuses to run earlier.

There is no separate pilot. The one run of the recipe did not measure use, and the gate covers the risk that it does not work
again.

## 4. Hypotheses and decision rules

A run is **converged** if it learned the task, its final accuracy is at least 0.90, and at least 100 swap pairs have both
clean answers right. H14a uses seeds converged in both arms, H14b converged O runs, H14c converged F runs. H14a and H14b
need at least 8; otherwise they are **not evaluable**. The rules are round 12's.

### H14a (primary): forced first, GPT-2 keeps using its thoughts

- **supported:** at least 70% of F runs use a thought, and more F than O runs do (one-sided exact McNemar test, p < 0.05);
- **falsified:** at most 30% of F runs use a thought;
- **use without forcing:** at least 70% of the runs in both arms use one, and the test does not separate them;
- otherwise **partial**.
- **Prediction:** supported. It rests on rounds 6 and 7 only. Two reasons for doubt: no GPT-2 model in round 11 showed any use of
  its thoughts, and in round 12's pilot the open arm learned this task almost perfectly.

### H14b: never forced, GPT-2 bypasses its thoughts

- **supported:** at least 70% of O runs bypass and at most 20% use; **falsified:** more than 30% use; otherwise **partial**.
- **Prediction:** supported.

### H14c: the thoughts F keeps using carry steps, not only the name or the answer

- **Evaluable** if at least 5 converged F runs use a thought and have a node-swap score.
- **supported:** at least 70% of them score above 0.5; **falsified:** at most 30%; otherwise **partial**.
- **Prediction:** none. The block forces only the *name* through the thoughts, so they may be a relay and not reasoning.

### What the paper will say

| result | claim |
|---|---|
| H14a supported | Training history can make a pretrained language model depend on its thoughts, on one synthetic task. If H14c is falsified, the text must add that the thoughts pass information on and do not carry the steps. |
| H14a falsified | In GPT-2 the route through the thoughts does not last. The claim about training history is limited to our small models. |
| use without forcing | GPT-2 uses its thoughts on this task either way, so history is not what decides here. |
| partial | The counts are given, with no claim in either direction. |
| gate not passed | The test could not be run, for the second time. |

### Descriptive

- ISR and accuracy at the end of phase 1 and after every second epoch of phase 2. This shows whether use fades, and so whether
  20 epochs were enough to judge.
- How many F runs learned the task, how long they took, and where the others got stuck.
- What removing the thoughts costs in each arm.

## 5. Code and tests

- `src/r14.py` (training; reuses the training step of `src/explore_forced.py` and the measures of `src/r12.py`),
  `src/analyze_r14.py`, `src/grid_r14.py` (refuses O until the gate is passed), `slurm/r14_run.sbatch`.
- `tests/test_r14.py`, 22 tests. They check that:
  - the schedule reproduces recipe 2's run epoch by epoch;
  - both arms see the same problems in the same stages and differ only in what is hidden, and phase 2 is open in both;
  - an interrupted run equals an uninterrupted one;
  - stuck runs are recorded and get no partner;
  - the smoke run stores no measure of use;
  - every outcome of H14a and H14b, the main outcomes of H14c, and the gate come out as written here.
- They pass with transformers 4.57.6 (Alpine's version) and with the newer version used here.

## 6. Compute

About 145 seconds per epoch on one A100 (round 12 and the exploration). A run as long as recipe 2's (28 + 20 epochs) takes about
2 hours. The slowest possible run takes about 5.

| | runs | A100-hours |
|---|---|---|
| F | 16 | 30–50 |
| O | 8–16 | 15–50 |

At 4 GPUs at once that is one to two days, plus queue time.

## 7. What had been seen before this draft

- All results of rounds 0–13, round 12's pilots (accuracy only) and the exploration (accuracy only).
- Recipe 2 was chosen by a rule fixed before the exploration, from accuracy alone. **No use measure has ever been computed for a
  GPT-2 model trained on this task.**
- The thresholds are those of earlier rounds. Sixteen seeds were chosen because only one run of the recipe exists. If 60% of
  runs learn the task, at least 8 of 16 do so with probability 0.86.

## 8. Limits known in advance

- One model, one synthetic task, one way of forcing.
- F runs that get stuck are dropped together with their partners, so the result is about models that *can* learn the forced route.
- F and O also differ in what the written steps could see during phase 1, not only in the final answer.
- "Keeps" means for 20 epochs. A slower fade would show only as a trend.
- Use means that the answer depends on the thoughts. It does not mean that they raise accuracy.
- Phase 2 gives a model that already answers well little reason to change. That is the mechanism we propose, not a flaw of the
  test, but it also means that the result says nothing about training that keeps pushing against the thoughts.

## 9. Rules carried over

- Every run is reported, stuck ones included. Reruns only after an infrastructure failure, with the identical command, and
  logged.
- No hypothesis, threshold, arm, seed or rule changes after the first F run.
- If the identity check or the test suite fails, the round stops.
- The final version, approved by the author, is committed and pushed with its code before the first run, smoke run included.
