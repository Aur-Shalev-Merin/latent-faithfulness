# PREREG_R15: does forced use of thoughts last when GPT-2 trains much longer?

**Status: APPROVED by the author on 2027-01-02, and committed and pushed before any round 15 run, the smoke run included.
Nothing had been trained at approval. Round 14's 12 saved models were confirmed to exist the same day, from their file sizes only.
The AI assistant wrote the design, the code and this text at the author's request. The idea for the round came from feedback on the
paper.**

In round 14, GPT-2 models that were first forced to answer through their thoughts mostly kept using them: 11 of 12 after 20
epochs in which nothing forced them to. But in 4 of the 12 the swap score was falling, mostly while the learning rate was being
lowered, and training ended there. So round 14 cannot say whether use lasts or only fades slowly. This round trains the same 12
models for 90 more epochs.

| | round 14, already done | round 15 | |
|---|---|---|---|
| epochs with nothing hidden | 10 at a constant learning rate, then 10 falling to 0 | **80 at the constant rate** | **then 10 falling to 0** |
| counted from the end of forcing | 1–20 | 21–100 | 101–110 |

**Runs:** the 12 forced-first runs that learned the task, seeds 1400–1403, 1406–1408 and 1410–1414, each continued from the model
saved at the end of round 14. All 12 are included, also the 4 in which use was fading and the one of these (1411) that no longer
counted as using a thought. No run is added later.

**The never-forced partners are not continued.** Their swap score stayed below 0.003 at every check of round 14. The question here
is whether forced use goes away, and that can be read from the forced models alone.

**Where the result goes:** into the next version of the paper, whatever it is.

## 1. What stays the same as in round 14

- **Task:** `src/r12_data.py`, level A. Problems are new in every epoch, and the sequence goes on where round 14 stopped, so no
  training problem repeats.
- **Training:** 5 thoughts, no written steps, nothing hidden. AdamW re-created every epoch, learning rate 1e-4, weight decay 0.01,
  batch 128. 17,920 questions per epoch.
- **Use:** the swap test. Thought j is replaced by the one from the twin question, and we count how often the answer follows. A
  model **uses a thought** if its highest score (ISR_any) is above 0.7 and **bypasses** if it is below 0.3.
- **Final test:** the same 2,000 questions as in round 14, used only at the end of training, with all of round 14's measures.

## 2. Checks during training

On round 14's 500 check questions: at the start, every 5 epochs at the constant rate, and every 2 epochs while it falls. Each
check stores the accuracy, the swap scores and, new in this round, the accuracy with every thought removed, which shows whether the
direct route gets better.

**Start check.** The saved models are loaded from disk, so each run first repeats round 14's last check. Accuracy must be within
0.01 of the recorded value, the swap score within 0.02, and the number of usable pairs within 10. If not, the run stops before
any training, and the round stops with it.

## 3. Order of the work

1. `python src/grid_r15.py check`: are all 12 saved models there? If any is missing, nothing is run and the plan goes back to
   the author. Missing models are not retrained under this plan.
2. A smoke run: some minutes on one GPU, seed 994, toy size. It trains its own toy round 14 model and continues it. It stores
   timings, losses and toy accuracies, but of the use measures only their names. Any fix is committed before step 3.
3. The 12 runs.
4. `src/analyze_r15.py`, which refuses to run until all 12 are finished. Until then only counts and the two sanity checks are
   read.

## 4. Hypotheses and decision rules

A run counts if its final accuracy is at least 0.90 and at least 100 swap pairs have both clean answers right, as in round 14. With
fewer than 8 such runs, nothing is evaluable. The numbers in brackets hold if all 12 count.

### H15a (primary): forced use lasts

- **supported:** at least 70% of the models use a thought at the end (9 of 12);
- **falsified:** at most 30% do (3 of 12);
- otherwise **partial**.
- **Prediction:** supported, held weakly. Eight models were steady in round 14, so at least one of the four fading ones must
  still be above 0.7, and none of the eight may drop out.

### H15b: more training at a constant learning rate lowers use

For each model, the mean swap score over epochs 70, 75 and 80 is compared with the mean over epochs 5, 10 and 15. A model **falls** if
the score drops by more than 0.10, and **rises** if it goes up by more than 0.10.

- **supported:** significantly more models fall than rise (exact one-sided sign test, p < 0.05). That takes at least 5 falls with
  no rise, or 7 with one;
- **falsified:** at most one model falls;
- otherwise **unclear**.
- **Prediction:** none.

### H15c: lowering the learning rate lowers use

The same rule, comparing epochs 86, 88 and 90 with epochs 70, 75 and 80.

- **Prediction:** more falls than rises. In round 14 most of the fading came while the rate was falling, but that was seen
  afterwards, in 4 models. By this rule (epochs 16–20 against 2–6) round 14 had 4 falls and no rise, p = 0.0625, so the same
  pattern would come out as **unclear**. With 12 models the rule finds only strong effects.

### What the paper will say

| result | claim |
|---|---|
| H15a supported | Once GPT-2 has been forced to use its thoughts, use mostly lasts for 110 epochs without forcing, on one synthetic task. |
| H15a partial | Forced use lasts in some models and not in others. The counts are given, and "a working route persists" is claimed only for the small models. |
| H15a falsified | In GPT-2, forced use fades with enough training. Round 14's result is described as temporary, and "a working route persists" is claimed only for the small models. |
| H15b supported | Added to any of these: use goes on falling while training continues. |
| H15c supported | Added to any of these: use falls when the learning rate is lowered, so how training ends matters. |

Together with H15a, the number of models that end as bypassing (below 0.3) is always given.

### Descriptive

- The course of every model: swap score, accuracy, accuracy without thoughts, and training loss.
- Whether the models whose direct route is better at the start are the ones that lose their use.
- Whether the gap in accuracy to the never-forced models (0.978 against 0.998 in round 14) closes.
- All of round 14's final measures, before and after, the node swap included.

## 5. Code and tests

- `src/r15.py` (training; the training step, tasks and measures are those of rounds 12 and 14), `src/analyze_r15.py`, `src/grid_r15.py`
  (refuses to start unless the 12 models are there and the smoke run has finished), `slurm/r15_run.sbatch`.
- `tests/test_r15.py`, 27 tests. They check that:
  - the seeds are the 12 that learned the task, and no problem was used in round 14 or is in a test set;
  - training starts from the saved weights, hides nothing, and follows the learning rate above;
  - a model that does not fit its round 14 record is refused, and nothing is stored;
  - an interrupted run equals an uninterrupted one;
  - the smoke command works from start to end and stores no measure of use;
  - every outcome of every rule comes out as written here, and the analysis waits for all 12 runs.
- They pass with transformers 4.57.6 (Alpine's version) and with the newer version used here.

## 6. Compute

Round 14 took 160 seconds per epoch and about 42 more per check. One run takes about 4.6 hours, final test included, and the 12 take
about **55 A100-hours**. The time limit is 6 hours. A run that hits it is submitted again with the same command and goes on from its
last finished epoch.

## 7. What had been seen before this draft

- All results of rounds 0–14, including every swap score of these 12 models. The question, and the comparison of the constant and
  the falling rate, come from those results.
- The thresholds 0.7, 0.3, 70% and 30% are those of earlier rounds. The 0.10 for a fall or a rise is new. It was chosen because
  round 14's steady models moved by at most 0.03 between the two windows and its fading ones by at least 0.21.
- The length of 80 epochs was chosen for its cost. It is four times what round 14 had.

## 8. Limits known in advance

- Twelve models, one architecture, one synthetic task, one way of forcing. With 9 of 12 the 95% interval is 0.47–0.91.
- These are the models that learned the forced route. Four of round 14's 16 did not.
- Round 14 ended with the learning rate at 0, and this round starts again at the full rate. That jump could itself change a
  model. The checks at epochs 5 to 15 show whether it did. A clean test of it would need new models.
- "Lasts" means for 110 epochs at this learning rate. No finite run can show that use never fades.
- The models already answer about 98% of questions correctly, so training pushes only weakly in either direction. The result says
  nothing about training that works against the thoughts.

## 9. Rules carried over

- Every run is reported. Reruns only after an infrastructure failure or a time-out, with the identical command, and logged.
- No hypothesis, threshold, seed or rule changes after the first of the 12 runs has started.
- If a start check, the identity check or the test suite fails, the round stops.
- The final version, approved by the author, is committed and pushed with its code before the first run, smoke run included.
