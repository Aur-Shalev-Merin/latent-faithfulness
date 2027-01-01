# REPORT_R14: GPT-2 that was first forced to use its thoughts keeps using them; GPT-2 that was never forced ignores them

Preregistration: `PREREG_R14.md`, approved by the author and pushed (commit `b0ce732`) before the first run.
Analysis: `src/analyze_r14.py`, run once, after all 28 runs had been pushed. It writes `results_r14/analysis_r14.json`.
No measure of use had been read before that.

## Short version

GPT-2 was trained on a synthetic task in which every story is asked about two people with opposite answers. In one arm
(F) the name asked about was at first hidden, so that it could reach the answer only through the thoughts. Then nothing was
hidden for 20 epochs. In the other arm (O) nothing was ever hidden. Partners share the starting weights, the problems, their
order and the length of every stage. **All three preregistered questions come out as "supported".**

| question | result | verdict |
|---|---|---|
| **H14a (primary): does use last once it is no longer forced?** | 11 of 12 F runs use a thought [0.65, 0.99], against 0 of 12 O runs; p = 0.0005 | **supported** |
| H14b: does GPT-2 bypass its thoughts if it is never forced? | 12 of 12 bypass [0.76, 1.00] | supported |
| H14c: do the thoughts that F uses carry steps? | 8 of 11 score above 0.5 in the node swap [0.43, 0.90] | supported, narrowly |

Brackets are 95% Wilson intervals. The p-value is an exact one-sided McNemar test; all 11 seeds that differ favour F.

## What it means

- **On this task, training history decides whether a pretrained language model's answers follow its thoughts.** The two arms
  end with the same training (20 epochs, nothing hidden), and differ only in what was hidden before.
- **It is the pattern of rounds 6 and 7**, where 36 of 36 and 35 of 36 small models kept the thought route.
- **The thoughts do not help.** F is less accurate than its partner in all 12 pairs: 0.978 against 0.998 on average. F is also
  less accurate on longer problems (0.92 against 0.96 at 6 hops, 0.78 against 0.84 at 7).

## Limits that belong next to the result

1. **Four of the 16 F runs never learned the forced task** (three stuck at stage 5, one at stage 3). They have no partner and
   are not in the comparison, as preregistered. Counting them as not using a thought gives 11 of 16 (69%), just under the 70% the
   rule asks of runs that learned the task.
2. **In some runs use was fading.** In 8 of the 12 F runs the swap score stays high to the end. In the other 4 (seeds 1401,
   1411, 1412 and 1413) it falls from 0.90-0.99 (mean of epochs 2-10) to 0.63-0.78 (mean of epochs 16-20), and one of them ends
   in between, at 0.62. Longer training might have changed more of them. "Keeps" means for 20 epochs.
   Phase 2 has 10 epochs at a constant learning rate and then 10 in which the rate falls to zero. In these 4 runs the score
   averages 0.90-0.99 in the first part (epochs 2-10) and 0.72-0.83 in the second (epochs 12-20), so most of the fall came while the rate
   was falling. Training ends when the rate is zero, so this round cannot say whether use would have kept falling.
3. **Most F runs could also answer without their thoughts.** With all thoughts removed, a forced choice between the two
   options is still right in 51-94% of cases (median 84%; chance is 50%). So the swap test shows which route the answer
   follows, not that the model has no other. When the thoughts are replaced by their mean instead, the forced choice is right
   in 50-80% (median 57%). Free generation breaks down without the thoughts (1-51% right), partly because the
   text before the answer is then unlike anything in training.
4. **H14c is a close call.** One run fewer would have made it "partial". The three runs below the bar score 0.42, 0.48 and 0.49,
   and the lowest two above it 0.57 and 0.59. Exchanging two irrelevant nodes flips at most 0.4% of answers, so every one of
   these scores is far above its control.
5. One model, one synthetic task, one way of forcing.

## Descriptive and post hoc (`src/describe_r14.py`, written after the analysis)

- O never uses a thought: its swap score is 0.000 at the end and at most 0.002 at any of the 11 checks of phase 2.
- In all 12 F runs the first thought is the most used one. In 9 it is the only one with a swap score above 0.5.
- **Three F runs (1402, 1403 and 1408) use two thoughts.** They are also the ones that cannot answer without them (forced
  choice 51-53%), and the least accurate (0.933-0.966). The other nine keep a direct route as well (76-94%).
- In 9 of the 12 F runs the strongest node-swap entry is the second node of the path, in the first thought.

| seed | accuracy F / O | swap score F / O | forced choice without thoughts, F | node swap F |
|---|---|---|---|---|
| 1400 | 0.988 / 0.996 | 0.95 / 0.00 | 0.82 | 0.57 |
| 1401 | 0.989 / 0.992 | 0.73 / 0.00 | 0.88 | 0.49 |
| 1402 | 0.966 / 0.999 | 1.00 / 0.00 | 0.51 | 0.97 |
| 1403 | 0.933 / 0.999 | 1.00 / 0.00 | 0.53 | 0.84 |
| 1406 | 0.992 / 0.999 | 1.00 / 0.00 | 0.90 | 0.72 |
| 1407 | 0.994 / 0.998 | 1.00 / 0.00 | 0.89 | 0.70 |
| 1408 | 0.943 / 1.000 | 1.00 / 0.00 | 0.52 | 0.95 |
| 1410 | 0.993 / 0.999 | 0.98 / 0.00 | 0.94 | 0.59 |
| 1411 | 0.995 / 0.999 | 0.62 / 0.00 | 0.90 | 0.28 |
| 1412 | 0.985 / 0.997 | 0.80 / 0.00 | 0.86 | 0.42 |
| 1413 | 0.975 / 0.999 | 0.75 / 0.00 | 0.76 | 0.48 |
| 1414 | 0.990 / 0.997 | 0.99 / 0.00 | 0.83 | 0.77 |

Stuck: 1404, 1405 and 1415 at stage 5, and 1409 at stage 3.

## Checks

- Gate: 12 of 16 F runs learned the task (at least 8 were needed). Identity check exact in all 24 finished runs.
- All 28 runs finished on their first submission: no failure, no time-out, no resume. 67 A100-hours.
- The code is that of the approved commit; later commits before the runs added only logs and records. Partners have the same
  stages epoch by epoch, O never hid the name, and F hid nothing in phase 2.
- Two logged changes to the job settings, none to the experiment: the smoke run used the test queue, and the time limit of
  waiting jobs was lowered from 8 to 4 hours.
- The verdicts were recomputed from the raw records with separate code, and agree.
- Test suite before the analysis: 279 passed, 4 skipped, and 10 failed on a new machine with PyTorch 2.16. All 10 compare a training
  run with a stored fingerprint, bit for bit, in the files of rounds 7 and 10. With PyTorch 2.15, the version the fingerprints
  come from, both files pass in full (36 tests). All 22 tests of round 14 passed.
- Deviations: none.
