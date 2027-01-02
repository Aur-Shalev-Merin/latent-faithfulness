# REPORT_R13: on ProsQA, Coconut's curriculum does all the work, and the thoughts add nothing

Preregistration: `PREREG_R13.md` (revision 1, commit `30cf57b`), approved by the author and pushed before the first run.
Analysis: `src/analyze_r13.py`, run once, after all 10 runs had been pushed. It writes `results_r13/analysis_r13.json`.
No accuracy had been read before that.

## Short version

GPT-2 was trained exactly as in round 11's Coconut arm, with the same seeds and stages, but with every thought left out:
the written steps were removed stage by stage and nothing replaced them. **It does as well as Coconut in every way we
measured.** All three predictions hold.

| question | result (10 paired seeds) | verdict |
|---|---|---|
| **H13a (primary): do thoughts add accuracy? (PC − PZ)** | 0.979 against 0.979; difference 0.000 [−0.005, 0.005] | **thoughts add nothing** |
| H13b: does the curriculum alone teach the direct route? (PZ − PB) | 0.979 against 0.784; difference 0.195 [0.189, 0.202]; p = 0.001 | curriculum teaches the direct route |
| H13c: does the model read the name as well without thoughts? (PC − PZ, 133 twins) | 0.762 against 0.768; difference −0.006 [−0.043, 0.031] | reads the name as well |

Intervals are 95% t intervals. The p-value is an exact one-sided sign-flip test, and 1/1024 is its smallest possible value.

## What it means

- **Round 11's missing baseline is no longer missing.** Coconut's 20-point lead over a no-thought model on ProsQA comes
  from its curriculum. A no-thought model with the same curriculum has no gap left to close.
- **Thoughts did not help during training either.** Round 11 showed only that the trained model does not use them.
- **"Need is sufficient for use" is no longer contradicted by GPT-2.** Round 11 found thoughts "needed" by a baseline
  without the curriculum, and unused. Against a baseline trained as well as the model, they are not needed. (0.979 is
  still below our 0.99 bar for a solved task, but so is the model with thoughts.)
- **It holds for this model and this benchmark.** It does not say that thoughts are useless elsewhere.

## The equal means are a coincidence

Both arms average 0.979125. The runs are different: over the 10 seeds, the difference ranges from −9 to +10 problems of
800, and the sum happens to be 0. The two arms' training losses separate once the first step is removed.

## Descriptive

| | PZ (no thoughts) | PC (Coconut) |
|---|---|---|
| accuracy after Coconut's 50 epochs | 0.969 | 0.966 |
| twins, all 800 | 0.513 | 0.521 |
| twins, rule wrong, answer 1–2 facts away | 0.400 | 0.408 |
| pairs where the rule is tied: both twins right | 0.761 | 0.802 |
| both twins get the same option | 0.500 | 0.492 |

- Validation accuracy follows the same path in both arms, within 0.02 at every 5-epoch check.
- PZ relies on ProsQA's name-blind shortcut as much as PC does. This is the first preregistered measurement of it.

## Checks

- 10 of 10 runs finished on their first submission: no failure, no resume, no memory event. 21 A100-hours.
- All runs used the approved code (`30cf57b`). Deviations: none.
- The comparison values for PC and PB had been published before the preregistration, and its margins were chosen knowing
  them.

## Added 2026-12-28: prior work this round overlooked

- **The original Coconut paper (Hao et al., 2024) already reports this kind of comparison.** Among its ablations on ProsQA:
  the same curriculum without thoughts, 95.5%; with pause tokens in place of thoughts, 96.6%; Coconut, 97.0%; Coconut
  without the curriculum, 76.1%. Implicit CoT, which has no thoughts either, reaches 98.2%. Its code has a switch for the version without thoughts (`no_thoughts`). `PREREG_R13.md`
  should have said so and did not. Nobody noticed until after the results.
- **So this round is a replication, not a new test.** What it adds: ten paired seeds, a margin fixed in advance, 10 more
  epochs of decay, and the twin questions. It narrows the difference from 1.5 points to 0.0 [-0.5, 0.5].
- The figures above were checked on 2026-12-29 against Table 1 of the paper (arXiv 2412.06769v4, read in full).
- On math problems (GSM8K) the same paper finds that thoughts do help: 34.1% against 21.6% without them and 24.1% with pause
  tokens. This round's verdict is about ProsQA only.
- The anonymous preprint's model card (read in full on this date) gives the same result with pause tokens and one seed:
  96.6% against 97.0%, p = 0.845. Outside the training distribution its two models differ, in both directions. This round
  did not test that.
- The manuscript behind that model card was read on 2027-01-02. Its numbers match the card. It says that it does not test a
  curriculum with no thought positions at all, which is what this round does. It also finds that giving its Coconut model
  another problem's thoughts leaves accuracy at 97.0%, in line with round 11. It rests on one seed.
- The verdicts above are unchanged.
