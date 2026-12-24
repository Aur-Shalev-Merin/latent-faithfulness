# PREREG_R13: does Coconut's curriculum need the thoughts at all?

**Status: APPROVED by the author (revision 1), and committed and pushed before any run. Nothing had been run at
approval. The code and analysis are written and tested. The round answers a gap that an independent AI review of the workshop draft pointed out. The AI assistant
wrote the design, the code and this text at the author's request.**

In round 11, GPT-2 trained with Coconut on ProsQA reached 97.9%, with or without its thoughts at test time. GPT-2
trained without thoughts reached 78.4%. We blamed the baseline: it had not been given the curriculum. But we never
trained the baseline that would show this. This round does.

| arm | training | runs |
|---|---|---|
| **PZ** (new) | Coconut's curriculum with every thought left out: at stage k the first k written steps are removed, and nothing replaces them | 10, seeds 1100–1109 |
| PC (round 11) | Coconut's curriculum with thoughts | 10, the same seeds |
| PB (round 11) | question and answer only, no curriculum | 10, the same seeds |

## 1. Why

- Removing thoughts at **test** time shows that the trained model does not use them. It does not show whether having
  them during **training** helped the model get there. Only PZ can.
- **If PZ matches PC,** the thoughts add nothing to accuracy on ProsQA, in training or at test time, and a fair
  baseline removes Coconut's advantage there.
- **If PZ falls short,** thoughts help GPT-2 learn even though it ends up not using them. The papers would have to
  say so, and to drop the suggestion that the curriculum is all the baseline lacked.

## 2. Setup

- PZ is round 11's arm PC in everything but the thoughts: seeds, pretrained weights, data order, 50 epochs in stages of
  5, 10 more epochs with the learning rate decayed to 0, optimiser, batch, precision and held-out problems (800).
- **Text at stage k:** `question\n <start> <end> steps[k+1..] ### answer <eos>`. From stage 6 on no step is left. The two
  markers stay, so that PZ and PC differ only in the thoughts between them.
- During the first 5 epochs, PZ and PC are the same computation (tested on CPU). GPU arithmetic is not bitwise
  reproducible, so on the cluster they are equivalent, not identical.
- The method resembles internalising a chain of thought step by step (Deng et al., 2024). It is not new.

## 3. Measures (after all 60 epochs, on the 800 held-out problems, in PZ's own final format)

- **Accuracy:** greedy exact match, as in round 11.
- **Twins:** forced choice on the same text asked about another person, with the opposite answer, in the groups of
  round 11's shortcut analysis. That analysis was post hoc in round 11. Here it is fixed in advance.
- PC's and PB's values are the ones already published in `results_r11/`. PC is measured with its thoughts.

## 4. Hypotheses and decision rules

Differences are paired by seed. Intervals are 95% t intervals, and p-values are exact one-sided sign-flip tests.
Fewer than 8 finished PZ runs: **not evaluable**.

### H13a (primary): thoughts add nothing to accuracy (PC − PZ)

- **thoughts add nothing:** the interval's upper end is below 0.02;
- **thoughts help:** the mean difference is at least 0.05, with p < 0.05;
- otherwise **partial**.
- **Prediction:** thoughts add nothing.

### H13b: the curriculum alone teaches the direct route (PZ − PB)

- **curriculum teaches the direct route:** the mean difference is at least 0.10, with p < 0.05;
- **curriculum alone does not help:** it is at most 0.02;
- otherwise **partial**.
- **Prediction:** curriculum teaches the direct route.

### H13c: without thoughts, the model reads the name as well (PC − PZ on the 133 twins that the name-blind rule gets wrong and whose answer is 3 or more facts away)

- **reads the name as well:** the interval's upper end is below 0.10;
- **thoughts help it read the name:** the mean difference is at least 0.10, with p < 0.05;
- otherwise **partial**.
- **Prediction:** reads the name as well. This is the least certain of the three.

### Descriptive

- Accuracy after Coconut's 50 epochs; validation accuracy every 5 epochs; every twin group; how often both twins get the
  same option.

## 5. Execution

- Alpine, one A100 per run, about 2.2 hours each: **about 22 A100-hours**.
- `sbatch ... --array=0-9 slurm/r13_run.sbatch`. The same command resumes a run after an infrastructure failure, and every
  such event is logged.
- **No dry run.** The only thing a dry run could show is accuracy, and accuracy is the outcome. The code is tested on
  CPU instead (`tests/test_r13.py`, 6 tests, with transformers 4.57.6 and 5.27).
- Analysis: `python src/analyze_r13.py`, after all 10 runs. No early look.

## 6. What had been seen before this draft

- Everything in round 11, including the values of PC and PB that PZ will be compared with. The margins (0.02, 0.05,
  0.10) were chosen knowing them.
- Round 12's pilots, where the same kind of training, without thoughts, learned a related task (0.988 and 0.998, one
  run each). This is why H13a and H13b predict what they do.
- No model has been trained this way on ProsQA by us. An anonymous preprint ("The Curriculum Is the Mechanism") reports,
  in a summary we have read, that pause tokens in place of thoughts nearly match Coconut there. PZ has no tokens at all in
  their place.

## 7. Rules carried over

- Every run is reported. No hypothesis, threshold, seed or rule changes after the first run.
- If the test suite fails, or a run cannot be finished, this is reported.
- This file, approved by the author, is committed and pushed before the first run.
