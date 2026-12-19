# REPORT_R9: without the curriculum, shallow models mostly bypass thoughts they do not need, but not all of them

Preregistration: `PREREG_R9.md` (commit `7767107`), pushed to GitHub before the first R9 run.
Analysis: `src/analyze_r9.py`, which implements the preregistered rules and writes
`results_r9/analysis_r9.json`. Every verdict below comes from that file.

`src/describe_r9.py` was written after the grid finished and after the analysis had been run. It adds
tables and writes `results_r9/descriptive_r9.json`. No verdict depends on it. Numbers the prereg does not
list are marked **post hoc**.

## Short version

- **H9a (primary): in L2 k\*=2 without the curriculum, thought models bypass their thoughts. Partial.**
  - No-thought models trained without the curriculum (NB) solve L2 k\*=2: all 20 score 1.000.
  - All 20 thought models (N) converged. 17 bypass their thoughts and 3 use one: bypass share 0.85
    [0.64, 0.95], use share 0.15 [0.05, 0.36]. The rule needed at least 0.90 bypassing for "supported"
    and more than 0.20 using for "falsified"; 0.85 and 0.15 fall in between.
  - With the curriculum, all 20 of the same seeds use a thought (R4). Without it, 3 do.
- **H9b: the same rule over every R9 setting the no-thought models solve. Partial.**
  - NB solves all four settings, including the three that R4's curriculum-trained no-thought models only
    nearly solved (L3 k\*=3, L4 k\*=4, L5 k\*=4).
  - 71 of 80 thought models bypass (0.89 [0.80, 0.94]) and 9 use a thought (0.11 [0.06, 0.20]). With the
    curriculum, 57 of the same 80 seeds use one (R4).
- **S9: thought models learn these settings without the curriculum. Learned.** 80 of 80 converged, all at
  accuracy 1.000, after a median of 1,000 steps (750–1,750).
- **So the paper's claim "without the curriculum, use followed need" is too strong.** Depth does not
  explain R7 and R8: the shallowest setting tested, which uses a thought in 20 of 20 seeds with the
  curriculum, bypasses in 17 of 20 without it. But some unneeded use survives without the curriculum.
  Over the seven settings trained without it that no-thought models solve, 9 of 116 thought models use a
  thought (R7 arm I: 0 of 36; R9 arm N: 9 of 80). In the three that no-thought models do not solve, 33 of
  36 do and none bypasses (R8 arm K). Use **mostly** follows need without the curriculum; with it, it
  does not.
- **Need depends on training, a third time.** R4 called L3 k\*=3, L4 k\*=4 and L5 k\*=4 nearly solved.
  Trained without the curriculum, no-thought models solve all three, and do better than with it in 51 of
  the 60 seeds (worse in 2). With R4's own nine solved settings, every one of R4's twelve settings is
  solved by no-thought models trained with one recipe or the other.

| without the curriculum (same seeds as R4) | no-thought mean accuracy (b) | use | in between | bypass | R4 use (with the curriculum) |
|---|---|---|---|---|---|
| L2 k\*=2 | 1.0000, solved | 3 | 0 | 17 | 20 |
| L3 k\*=3 | 0.9999, solved (R4: 0.9935, nearly) | 1 | 0 | 19 | 15 |
| L4 k\*=4 | 0.9999, solved (R4: 0.9932, nearly) | 4 | 0 | 16 | 12 |
| L5 k\*=4 | 0.9996, solved (R4: 0.9966, nearly) | 1 | 0 | 19 | 10 |
| all four | | **9** | 0 | 71 | **57** |

| every setting trained without the curriculum so far | settings | use | in between | bypass |
|---|---|---|---|---|
| no-thought models solve it (R7 I: L4 k\*=3, L6 k\*=3, L6 k\*=4; R9 N) | 7 | 9 | 0 | 107 |
| no-thought models do not (R8 K: L2 k\*=3, L2 k\*=4, L3 k\*=4) | 3 | 33 | 3 | 0 |

## Verdicts

| test | rule | result | verdict |
|---|---|---|---|
| H9a (primary) | L2 k\*=2 solved by NB, ≥ 15 converged N runs there; supported at ≥ 0.90 bypassing; falsified at > 0.20 using | solved (b = 1.000); 20 evaluable; 17 bypass = 0.85 [0.64, 0.95]; 3 use = 0.15 [0.05, 0.36]; none excluded | **partial** |
| H9b (secondary) | converged N runs in cells NB solves, ≥ 30 runs from ≥ 2 cells; same rule | 4 cells solved; 80 evaluable; 71 bypass = 0.89 [0.80, 0.94]; 9 use = 0.11 [0.06, 0.20] | **partial** |
| S9 (secondary) | ≥ 40 N runs; learned at a converged share ≥ 0.80; not learned below 0.50 | 80/80 = 1.00 [0.95, 1.00]; 20/20 in each cell | **learned** |

H9b includes L2 k\*=2, so it is not independent of H9a.

## Checks

- 160 of 160 jobs finished, with no failure and no rerun: 80 N, 80 NB. Compute: 12.5 CPU-hours (8.3 N,
  4.2 NB), 3.15 hours on 4 workers (the prereg estimated about 14 CPU-hours likely, 70 at worst).
- Identity patch bitwise exact in 80 of 80 thought runs.
- Every run had a single stage with every batch at k\* (`fixed`). The block and the mixed phase were off
  in every run. No run hit the 20,000-step cap.
- Test suite: 133 passed before the grid (`results_r9/tests_pre_run.log`) and after it
  (`results_r9/tests_post_run.log`).
- Deviations: none in the runs or in the decision rules. `src/describe_r9.py` was written after the
  primary analysis had been run.

## Need without the curriculum (NB)

| cell | NB accuracy, min–max | NB runs ≥ 0.999 | R4 no-thought, same seeds, min–max | R4 runs ≥ 0.999 | seeds better / worse / equal without the curriculum |
|---|---|---|---|---|---|
| L2 k\*=2 | 1.000–1.000 | 20 | 0.99875–1.000 | 19 | 5 / 0 / 15 |
| L3 k\*=3 | 0.999–1.000 | 20 | 0.971–1.000 | 3 | 19 / 0 / 1 |
| L4 k\*=4 | 0.9995–1.000 | 20 | 0.980–1.000 | 5 | 18 / 0 / 2 |
| L5 k\*=4 | 0.998–1.000 | 18 | 0.984–1.000 | 8 | 14 / 2 / 4 |

(Run counts at ≥ 0.999 and the min–max ranges are **post hoc**, from `descriptive_r9.json`.)

All four cells are solved by NB, so H9a and H9b were both evaluable on every N run. The three settings
R4 classed as nearly solved are solved without the curriculum by 0.00065–0.0009 above the 0.999
boundary. The closest, L5 k\*=4 (0.99965), is about 2.6 answers in 4,000 per run above it; two of its 20
runs are below 0.999 (0.998 and 0.9985).

## H9a and H9b in detail

- **Status by cell, N against R4 on the same seeds (N|R4):**
  - L2 k\*=2: bypass|use 17, use|use 3.
  - L3 k\*=3: bypass|use 14, bypass|bypass 4, bypass|middle 1, use|use 1.
  - L4 k\*=4: bypass|use 9, bypass|bypass 7, use|use 3, use|middle 1.
  - L5 k\*=4: bypass|use 10, bypass|bypass 9, use|bypass 1.
- Of R4's 57 users on these seeds, 50 bypass without the curriculum and 7 still use a thought. Of R4's 23
  non-users, 2 use a thought without it (L4 k\*=4 seed 416, in between in R4 at 0.47; L5 k\*=4 seed 405,
  a bypasser in R4 at 0.00). **Post hoc:** exact one-sided McNemar, fewer users without the curriculum:
  50 against 2 discordant seeds, p = 3 × 10⁻¹³.
- **Pooled with R7 arm I (post hoc).** R7 arm I trained R4's seeds 400–411 in three more solved settings
  without the curriculum. Over the 116 seeds of R7 I and R9 N, R4's thought models (with the curriculum)
  use a thought in 77 and the models trained without it in 9. 70 seeds use one only with the curriculum,
  2 only without it (exact one-sided McNemar, p = 6 × 10⁻¹⁹).
- **The users** (all converged at accuracy 1.000):

| run | swap score | node held by thought 1, 2, … | first logged use (step) | R4, same seed |
|---|---|---|---|---|
| L2 k\*=2 s407 | 1.000 | 1, – | 1,250 | use (1.000) |
| L2 k\*=2 s414 | 1.000 | 1, – | 500 | use (0.9995) |
| L2 k\*=2 s418 | 0.7725 | –, 1 | never above 0.7 in the log | use (1.000) |
| L3 k\*=3 s411 | 1.000 | 1, –, 2 | 500 | use (0.9995) |
| L4 k\*=4 s402 | 1.000 | 1, 2, 3, – | 750 | use (1.000) |
| L4 k\*=4 s405 | 1.000 | 1, 2, –, – | 750 | use (1.000) |
| L4 k\*=4 s416 | 1.000 | 1, 2, 3, – | 750 | middle (0.468) |
| L4 k\*=4 s419 | 1.000 | 1, 2, 3, – | 1,000 | use (0.9995) |
| L5 k\*=4 s405 | 1.000 | 1, 2, 3, – | 750 | bypass (0.000) |

  "Node held" is the cross-function readout: thought j holds node m if, when swapped into a prompt with
  another function, it makes the model answer as if its chain had reached m (1 = f(x), 2 = f(f(x)), …);
  "–" means no node reaches a share of 0.5. **Post hoc:** in 8 of the 9 users thought 1 holds f(x), and in
  5 (all in L4 k\*=4 and L5 k\*=4) thoughts 1, 2 (and 3) hold f(x), f²(x) (and f³(x)): one hop per
  thought. Among R4's 57 users of the same cells and seeds (readouts from R5 arm F), thought 1 holds f(x)
  in 25 and the one-hop-per-thought chain appears in 5.
- **All-or-nothing holds:** among the 80 converged runs, 67 have a swap score below 0.1, 4 between 0.1
  and 0.3, 1 between 0.7 and 0.9 and 8 above 0.9; none is in between (0.3–0.7). The four bypassers
  above 0.1 are L2 k\*=2 s401 (0.175) and s416 (0.228), and L3 k\*=3 s400 (0.145) and s415 (0.124).
- **Mean ablation (post hoc):** replacing a used thought with its mean costs users 0.36–0.78 of accuracy
  (largest over thoughts). Bypassers lose a median of 0.00. The four bypassers with swap scores above 0.1
  are the only ones that lose more than 0.05: 0.07, 0.08, 0.14, and 0.36 (L2 k\*=2 s416, swap score
  0.23). They are counted as bypassers by the preregistered swap-score rule.

## Descriptive (listed in the prereg)

- **Steps to criterion (median, range):**
  - N: L2 k\*=2 1,000 (750–1,500); L3 k\*=3 1,000 (750–1,250); L4 k\*=4 1,500 (750–1,750); L5 k\*=4
    1,000 (750–1,500).
  - NB: 1,250 (1,000–2,500); 1,000 (1,000–1,000); 1,500 (1,250–2,000); 1,000 (500–1,750).
  - R4's curriculum length on the same seeds, thought models: 1,000; 1,250; 1,750; 1,750. No-thought
    models: 2,000; 2,750; 3,750; 3,750.
  - Without the curriculum, no-thought models reach the criterion about as fast as thought models do,
    and 1.6 to 3.8 times faster (by the median) than with it.
- **Over training (the 250-step log):**
  - status at the first log point at which a run has converged, and at the end: bypass → bypass 63,
    use → use 8, in between → use 1; 8 runs (all bypassers at the end) never logged an accuracy of 0.95
    during the main phase (the log uses its own 500 samples, and the stage ends on a separate check);
  - users' first logged swap score above 0.7: step 500 (2), 750 (4), 1,000 (1), 1,250 (1); one user
    (L2 k\*=2 s418, final 0.7725) never logged one;
  - the largest swap score before a run first logs accuracy ≥ 0.95: 0.21–0.82, median 0.25;
  - for runs that do not end as users, the largest swap score from then on: 0–0.098, median 0.018. As in
    R7 and R8 without the curriculum, influence of the thoughts early in training (about 0.25, at
    accuracy 0.30–0.52 at step 250) fades once the run converges.
- **Attention** from the answer position to x (largest head): users 0.096 (median, 9 runs), bypassers
  0.93 (71).
- **Every setting trained without the curriculum** (R7 I, R8 K, R9 N; class from the matching no-thought
  models):

| setting | source | b | class | use | in between | bypass |
|---|---|---|---|---|---|---|
| L4 k\*=3 | R7 I | 1.0000 | solved | 0 | 0 | 12 |
| L6 k\*=3 | R7 I | 1.0000 | solved | 0 | 0 | 12 |
| L6 k\*=4 | R7 I | 0.99996 | solved | 0 | 0 | 12 |
| L2 k\*=2 | R9 N | 1.0000 | solved | 3 | 0 | 17 |
| L3 k\*=3 | R9 N | 0.99991 | solved | 1 | 0 | 19 |
| L4 k\*=4 | R9 N | 0.99988 | solved | 4 | 0 | 16 |
| L5 k\*=4 | R9 N | 0.99965 | solved | 1 | 0 | 19 |
| L3 k\*=4 | R8 K | 0.9971 | nearly | 9 | 3 | 0 |
| L2 k\*=3 | R8 K | 0.98996 | unsolved | 12 | 0 | 0 |
| L2 k\*=4 | R8 K | 0.9252 | unsolved | 12 | 0 | 0 |

## What R9 says (interpretation)

- **Depth does not explain R7 and R8.** The concern was that thought models without the curriculum used
  their thoughts in R8 because those settings were shallow. L2 k\*=2 is the shallowest setting there is
  here, and the curriculum makes all 20 of its seeds use a thought. Without the curriculum, 17 of the same
  20 bypass. Across the four settings, the curriculum adds use in 50 seeds and removes it in 2.
- **But "without the curriculum, use followed need" no longer holds as stated.** 9 of 80 thought models
  use a thought that a no-thought model trained the same way does not need. The preregistered rule calls
  this partial, not falsified (at most 20% using) and not supported (fewer than 90% bypassing). The
  accurate statement is that without the curriculum, use mostly follows need: 9 of 116 runs use a thought
  where it is not needed, against 33 of 36 where it is.
- **The leftover use sits mostly in seeds that use a thought with the curriculum too** (7 of 9), as in
  R8's hop mixture (5 of 5). Something in the seed's initialisation and data favours the thought route
  under either recipe, and the curriculum turns that tendency into use in most seeds.
- **Exploratory, post hoc: the leftover use may depend on shape.** 8 of the 9 users are in settings with
  as many layers as hops (L2 k\*=2, L3 k\*=3, L4 k\*=4: 8 of 60). In settings with more layers than hops,
  1 of 56 uses a thought (R9 L5 k\*=4: 1 of 20; R7 arm I: 0 of 36). With as many layers as hops a direct
  route has one layer per hop and no slack, which could make it harder to find first. This was not a
  preregistered comparison, the settings differ in more than shape, and it rests on 9 users.
- **Users without the curriculum decide early.** Every user that logged use did so by step 1,250, and
  status at the first converged log point matched the end in 71 of the 72 runs that logged one (the
  exception was in between and ended as a user). In five users the thoughts hold f(x), f²(x), f³(x) in
  order, against 5 of R4's 57 curriculum-trained users of the same seeds.
- **The baseline lesson, a third time.** With the curriculum (R4), L3 k\*=3, L4 k\*=4 and L5 k\*=4 are
  nearly solved; without it, they are solved, with every seed at 0.998 or more. Need measured with
  curriculum-trained no-thought models overstates it here too. Under the best recipe tried, none of R4's
  twelve settings needs thoughts, so every R4 user, including the 37 in these three settings, used a
  thought it did not need.

**Limits:**

- **Partial verdicts.** H9a's evaluable set has 20 runs; the Wilson interval for the share using spans
  0.05–0.36, so the data cannot tell a 5% residual from a 30% one in L2 k\*=2 alone. H9b's 80 runs narrow
  it to 0.06–0.20.
- **Need is still measured against the recipes tried.** A no-thought model trained some other way might
  do better still where R8 found thoughts needed.
- **The shape reading is exploratory** (above).
- Every threshold was written knowing R4, R7 and R8 (prereg Section 7, which also records how the round
  was proposed and approved).

## Files

- `PREREG_R9.md`: the preregistration.
- `src/grid_r9.py`, `src/analyze_r9.py`: the grid and the preregistered analysis.
- `tests/test_analyze_r9.py`: tests of the decision rules and helpers.
- `src/describe_r9.py`: descriptive and post hoc tables.
- `results_r9/analysis_r9.json`, `results_r9/descriptive_r9.json`: outputs.
- `results_r9/{N,NB}`: per-run records and logs (models are not committed).
- `results_r9/grid_stdout.log`: grid log.
- `results_r9/tests_pre_run.log`, `results_r9/tests_post_run.log`: test suite before and after the grid.
