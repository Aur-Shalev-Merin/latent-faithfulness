# REPORT_R7: a race between two working routes, and training without the curriculum

Preregistration: `PREREG_R7.md` (commit `60d829e`), pushed to GitHub before the first R7 run.
Analysis: `src/analyze_r7.py`, which implements the preregistered rules and writes
`results_r7/analysis_r7.json`. Every verdict below comes from that file.

`src/describe_r7.py` was written after the grid finished and after the analysis had been run. It adds
tables and writes `results_r7/descriptive_r7.json`. No verdict depends on it. Most of what it adds is
listed as descriptive in the prereg (per-seed agreement between arms, ranges); numbers the prereg does
not list are marked **post hoc**.

## Short version

- **H7a: the first route persists even when both routes work. Supported.**
  - Every model was trained until each route worked on its own: accuracy at k\* ≥ 0.95 with the
    thoughts erased, and ≥ 0.95 with the start node blocked. All 108 mixed-phase runs passed this check.
  - After release, 35 of 36 thought-first models use a thought (JT2). Only 2 of 36 direct-first models
    do (JD2). Difference 0.92; 33 discordant seeds, all favouring JT2; exact one-sided McNemar
    p = 1.2 × 10⁻¹⁰.
  - The mixed phase changed almost nothing. JT2 matches R6 G2 (thought route first, no mixed phase) in
    35 of 36 seeds. JD2 matches R5 D (direct route first, no mixed phase) in 32 of 36, and has the same
    number of users (2).
  - With neither route first (JS, both learned together from scratch), 26 of 36 use a thought.
- **H7b: without the curriculum, more runs use a thought. Falsified, in the opposite direction.**
  - Trained straight at k\* hops from step 0, **none** of 36 thought models uses a thought (I). With the
    curriculum, the same seeds and initialisations give 20 of 36 (R4).
  - Every one of the 36 bypasses its thoughts completely: swap score 0.000 and mean-ablation drop
    0.000 in every run. All 36 converged, at accuracy ≥ 0.9997.
- **S7: thoughts are used where they are not needed, without the curriculum too. Fails.**
  - No-thought models trained without the curriculum solve all three cells (IB: mean accuracy 1.000,
    1.000 and 0.99996), so thoughts are not needed in them. Among the 36 converged thought models
    there, 0 use a thought (Wilson [0, 0.10]).
  - So R4's finding that small models use thoughts they do not need depends on the hop curriculum.
    Without it, in these settings, they never do.
- **Taken together:** training history decides use even more strongly than R5 and R6 showed. Which
  route was learned first decides it even when both routes work. Whether the hops were learned one
  stage at a time decides whether any thought route appears at all in settings that do not need one.

| the same 36 seeds (L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411) | use a thought |
|---|---|
| without the curriculum (I) | **0 / 36** |
| from a solved no-thought model (R5 D) | 2 / 36 |
| direct route first, then both routes trained, then released (JD2) | **2 / 36** |
| from scratch (R4) | 20 / 36 |
| from scratch, restarted (R6 H, control) | 21 / 36 |
| both routes trained together from scratch, then released (JS2) | **26 / 36** |
| thought route first, then both routes trained, then released (JT2) | **35 / 36** |
| with the thought route forced, then released (R6 G2) | 36 / 36 |

## Verdicts

| test | rule | result | verdict |
|---|---|---|---|
| manipulation check (J1) | accuracy at k\* ≥ 0.95 with thoughts erased and with the block on | JT1 36/36, JD1 36/36, JS1 36/36; lowest erased 0.965, lowest blocked 0.998 | passed |
| H7a (primary) | ≥ 30 evaluable seeds; supported if d ≥ 0.50 and McNemar p < 0.05; falsified if d < 0.15 | 36 evaluable; JT2 35/36 = 0.97 [0.86, 0.995]; JD2 2/36 = 0.06 [0.02, 0.18]; d = 0.92; discordant 33 vs 0; p = 1.2 × 10⁻¹⁰ | **supported** |
| H7b (secondary) | ≥ 30 evaluable seeds; falsified if no more users in I than in R4; supported if more and p < 0.05 | 36 evaluable; I 0/36, R4 20/36; discordant 0 vs 20; p = 1.0 | **falsified** |
| S7 (secondary) | ≥ 20 runs; holds at a share ≥ 0.20; fails below 0.05 | all three cells solved without the curriculum; 0/36 = 0.00 [0.00, 0.10] | **fails** |

No seed was excluded from any test: every J1 run passed the manipulation check, and every J2, I and
R4 run in these seeds converged.

## Checks

- 180 of 180 jobs finished, with no failure and no rerun: 108 J jobs (J1 then J2) and 72 I and IB jobs.
  Compute: 46.8 CPU-hours, 11.8 hours on 4 workers (the prereg estimated about 56 CPU-hours and 14–19
  hours).
- Identity patch bitwise exact in 252 of 252 thought runs.
- The mixed phase was on in every J1 run and off in every J2 run. The block was off in every run's
  measurements. Every I and IB run had a single stage at k\*.
- Test suite: 117 passed before the grid (`results_r7/tests_pre_run.log`) and 117 passed after it
  (`results_r7/tests_post_run.log`).
- Deviations: none in the runs or in the decision rules. `src/describe_r7.py` was written after the
  primary analysis had been run.

## H7a in detail

Use by cell (all runs converged unless stated):

| cell | R4, scratch | R5 D, direct first | JD2, direct first + mixed | JS2, scratch + mixed | JT2, thought first + mixed | R6 G2, thought first |
|---|---|---|---|---|---|---|
| L4 k\*=3 | 6/12 | 1/12 | 1/12 | 8/12 | 12/12 | 12/12 |
| L6 k\*=3 | 6/12 | 0/12 | 0/12 | 11/12 | 12/12 | 12/12 |
| L6 k\*=4 | 8/12 | 1/12 | 1/12 | 7/12 | 11/12 | 12/12 |
| total | 20/36 | 2/36 | 2/36 | 26/36 | 35/36 | 36/36 |

- The one JT2 run that bypasses (L6 k\*=4, seed 403) was not converged with both routes open at the end
  of its mixed phase. It uses a thought in R4 and in G2.
- The two JD2 users (L4 k\*=3 seed 402; L6 k\*=4 seed 410) are not R5 D's two users (L4 k\*=3 seed 403;
  L6 k\*=4 seed 405), which bypass in JD2.
- Every J2 run converged (accuracy ≥ 0.9993). Users' largest mean-ablation drop: JT2 0.67–0.82, JD2
  0.63–0.78, JS2 0.58–0.80. Bypassers': at most 0.06.

## H7b and S7 in detail

- **Steps to criterion:** I and IB both reached accuracy 0.95 at k\* after a median of 500 steps
  (500–1,500), then trained the preregistered 3,000 extra steps. Every I and IB run converged
  (accuracy ≥ 0.9997).
- **R4 status of the same seeds:** 20 use, 15 bypass, 1 in between. Without the curriculum all 36
  bypass: the 20 R4 users and the 1 in-between run all become bypassers, and no R4 bypasser changes.
- **Over training** (the ISR log every 250 steps of the main phase, 500 pairs):
  - at 250 steps, no run has converged (accuracy 0.40–0.53), and the thoughts have some influence
    (swap score 0.22–0.28);
  - at 500 steps, 21 runs have converged and the swap score is 0.00–0.21 (median 0.004);
  - at no log point at which a run was converged did its swap score exceed 0.032.
  - So no run passed through a phase of using its thoughts once it could do the task. The early
    influence comes and goes before the model can do the task.
- **Attention from the answer position to x** (largest per-head mean over layers): median 0.96 in the
  36 I runs, as in R4's bypassers.

## Descriptive (listed in the prereg)

**The mixed phase (J1)**, measured at its end:

| start | curriculum steps, median (range) | erased, min | blocked, min | both open, below 0.95 | use / middle / bypass / not converged |
|---|---|---|---|---|---|
| JT, thought first | 3,375 (2,000–7,250) | 0.965 | 1.000 | 6 | 27 / 3 / 0 / 6 |
| JD, direct first | 1,000 (750–3,750) | 0.996 | 0.998 | 3 | 1 / 2 / 30 / 3 |
| JS, scratch | 3,000 (2,000–8,250) | 0.986 | 0.9998 | 23 | 11 / 1 / 1 / 23 |

- Status is measured with neither manipulation on, which the mixed phase never trained. Each route
  works alone, but with both open some models fall below 0.95, most often those trained from scratch
  (23 of 36; median accuracy of all 36 JS1 runs 0.90).
- One JT1 and one JS1 run reached the 5,000-step stage cap in a stage; both then passed the
  manipulation check.

**The loaded model at release** (accuracy at k\*, 4,000 samples, median and range):

| start | without thoughts | with thoughts | block on | thoughts erased |
|---|---|---|---|---|
| JT2 | 0.38 (0.31–0.61) | 0.99 (0.67–1.00) | 1.00 (≥ 0.9995) | 1.00 (≥ 0.966) |
| JD2 | 0.95 (0.27–1.00) | 1.00 (0.43–1.00) | 1.00 (≥ 0.998) | 1.00 (≥ 0.995) |
| JS2 | 0.35 (0.22–0.54) | 0.91 (0.68–1.00) | 1.00 (≥ 0.9995) | 1.00 (≥ 0.985) |

- "Without thoughts" removes the thought positions; "thoughts erased" keeps them but zeroes every
  fed-back vector. The thought-first and scratch models solve the task with erased thoughts but not
  without thought positions. Their direct route uses the thought positions as extra places to compute,
  attending to the prompt, without passing anything through the thought vectors. The direct-first
  models mostly keep R4's direct route, which needs no thought positions.
- Every J2 curriculum took 750 or 1,000 steps.

**From mixed (J1) to released (J2) status:**

| start | transitions |
|---|---|
| JT | use→use 27; middle→use 3; not converged→use 5; not converged→bypass 1 |
| JD | bypass→bypass 29; bypass→use 1; middle→bypass 2; not converged→bypass 2; not converged→use 1; use→bypass 1 |
| JS | use→use 11; middle→use 1; not converged→use 14; not converged→bypass 9; bypass→bypass 1 |

**Agreement with earlier rounds on the same seeds** (status, run by run):

- JT2 against R6 G2: same in 35 of 36.
- JD2 against R5 D: same in 32 of 36 (both have 2 users, on different seeds).
- JS2 against R4: same in 18 of 36 (JS2 use and R4 bypass: 6 seeds; the reverse: 11). Which seeds use a
  thought when no route comes first is not fixed by the seed.

**Cross-function readout of the most-used thought (j\*, m̂), users only:**

- JT2: j1 m0 in 34, j2 m1 in 1.
- JD2: j1 m2 in 1, j3 m2 in 1.
- JS2: j1 m0: 3; j1 m1: 9; j1 unclassified: 1; j2 m1: 10; j2 m2: 2; j3 m1: 1.
- I: no users.

**Readout of every thought (post hoc).** All 35 JT2 users keep the forced models' chain: thought 1
holds x, and each later thought holds one more hop (k\*=3: 0, 1, 2 in 24 runs; k\*=4: 0, 1, 2, 3 in 11).
JS2 users are mixed. 11 of 26 hold x in thought 1, which R4 users never do in their most-used thought.

**Attention from the answer position to x** (largest per-head mean over layers, median):

| arm, status | n | median |
|---|---|---|
| I, bypass | 36 | 0.958 |
| JT2, use | 35 | 0.153 |
| JT2, bypass | 1 | 0.998 |
| JD2, use | 2 | 0.547 |
| JD2, bypass | 34 | 0.998 |
| JS2, use | 26 | 0.128 |
| JS2, bypass | 10 | 0.998 |

## What R7 says (interpretation)

- **History persists when both routes work.** R5 and R6 left open whether "the first route persists"
  only meant that a route which is the only working one is kept. In R7, every model first learned both
  routes to near-perfect accuracy, each on its own. After release, thought-first models still use their
  thoughts (35/36) and direct-first models still do not (2/36), almost exactly as without the mixed
  phase. Having a working alternative does not undo the effect of which route came first.
- **The curriculum is what creates use in settings that do not need it.** This reverses the
  preregistered prediction. The race picture said that the one-hop stage gives the direct route a head
  start, so removing it should raise use. Instead, removing it removed use entirely: 0 of 36, against
  20 of 36. The thoughts influence the output early in training without the curriculum, but by the time
  the model can do the task, they no longer do. The mechanism is not tested here. One possibility is
  that adding one hop at a time lets a model extend a working one-hop computation through a thought,
  while learning all k\* hops at once favours a single direct computation.
- **What this does to the story.** "Training history decides use" is stronger: two parts of history, the
  first route and the curriculum, each move use from near 0 to near all. "Need does not decide use" is
  narrower: the evidence that small models use thoughts they do not need comes from curriculum training
  only. Coconut-style training uses such a curriculum, so the finding is relevant to practice. But
  without it, in these settings, use matched need.

**Limits:**

- Three cells, all solved, 12 seeds each. R7 did not train without the curriculum in cells that need
  thoughts. So it does not show whether, without the curriculum, thoughts are used where they are needed,
  or whether those cells can be learned at all.
- Removing the curriculum changes several things at once: no one- or two-hop training, no stages, and a
  shorter main phase (median 500 steps, against 1,250 (750–2,500) for R4's curriculum on these seeds;
  both are followed by the same 3,000 extra steps; **post hoc**). R7 cannot say which matters. The
  `--no_curriculum mix` variant (hops sampled from 1 to k\* from step 0), piloted but not run, would
  separate the first two.
- In the mixed phase, each step trained one route; the two were never trained open together. "Both
  routes work" means each works on its own. With both open, many models first had to settle on one, and
  the release is where they did so.
- The direct route the thought-first and scratch models learned with erased thoughts uses the thought
  positions as extra computation. It is not the same direct route that the direct-first models have, which
  needs no thought positions. So the starts differ in more than which route came first.
- The design was proposed by the AI assistant after R6 and approved by the author. H7a's and H7b's
  directions were written knowing all earlier rounds.

## Files

- `PREREG_R7.md`: the preregistration.
- `src/grid_r7.py`, `src/analyze_r7.py`: the grid and the preregistered analysis.
- `src/describe_r7.py`: descriptive and post hoc tables.
- `results_r7/analysis_r7.json`, `results_r7/descriptive_r7.json`: outputs.
- `results_r7/{I,IB,JT1,JT2,JD1,JD2,JS1,JS2}`: per-run records and logs (models are not committed).
- `results_r7/grid_stdout.log`, `results_r7/grid_progress.log`: grid logs.
- `results_r7/tests_pre_run.log`, `results_r7/tests_post_run.log`: test suite before and after the grid.

## Correction to the disclosure (added during round 9)

PREREG_R7 says the round followed "outside feedback on the paper draft", shared by the author. The
author has since stated that this feedback came from an AI: the author sent the draft to a separate
Claude session and passed its critique on. The same holds for the reviewer whose suggestion PREREG_R5
tests (already identified as another AI model in REPORT_R4's second addendum) and for the feedback that
proposed round 9. The preregistrations are left as committed; this note corrects them.

## Addendum: use can come and go during the curriculum (post hoc)

An independent review of the paper found that its sentence "under the curriculum, no run, at any stage, went from using
a thought to bypassing it" is wrong for this round. Counted from the stored records (`src/check_reversals.py`):

- 4 of the 36 released direct-first runs (JD2) scored above 0.7 at the end of an early stage and bypass at the end:
  L4k3 seeds 405, 407 and 408, and L6k4 seed 409.
- 6 of the 108 mixed-phase runs went from above 0.7 at one stage end to below 0.3 later: 1 in JD1 and 5 in JS1. In that
  phase each step allows only one route.
- No run of rounds 5 and 6, and no other released run of this round, did so.
- Once the curriculum is over, use stays: all 269 runs of rounds 4-7 that used a thought at that point, outside the
  mixed phase, still did after full training.

The preregistered verdicts of this round use the final models only and do not change. The paper has been corrected.
