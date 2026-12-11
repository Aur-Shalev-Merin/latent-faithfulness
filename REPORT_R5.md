# REPORT_R5: what decides whether a latent model uses its thoughts, and what the thoughts hold

Preregistration: `PREREG_R5.md` (commit `4e3ef56`), pushed to GitHub before the first R5 run.
Analysis: `src/analyze_r5.py`, which implements the preregistered rules and writes
`results_r5/analysis_r5.json`. Every verdict below comes from that file.

`src/describe_r5.py` (written after the grid finished and after the analysis had been run) computes
the descriptive tables that the prereg lists under each arm and writes
`results_r5/descriptive_r5.json`. No verdict depends on it. The few numbers that the prereg does not
list are marked **not in the prereg**.

R5 has five arms, each with its own question and decision rule. There is no round-level verdict.

## Short version

- **A, initialisation against data order: partial.**
  - The initialisation matters: η²_init = 0.33, permutation p = 0.041. With no effect, about 0.17 is
    expected.
  - It does not decide: the rule needed p < 0.01 and η² ≥ 0.5.
  - The order of the training data shows no effect: η²_data = 0.12, p = 0.73.
  - S5 replicates: users finish the curriculum faster than bypassers (p = 0.023).
- **B, a much stronger push: settled.**
  - 12,000 extra steps at a constant learning rate changed the status of 1 of 16 runs.
  - That one run lost accuracy (0.82) and stayed a bypasser. No run switched between using and
    bypassing.
  - Users drifted further toward use: 7 of 8 rose, all 8 ended at ISR_any ≥ 0.9995.
- **C, when use is decided: C1 holds, and C2 reads "split later".**
  - After the one-hop stage, all 75 arm-A runs bypassed their thought (C1).
  - At the end of the two-hop stage, only 36 of 66 runs already had their final status (C2).
  - 30 of the 44 eventual users were still bypassing at that point.
  - No run went from using a thought at one stage to bypassing it at the next.
- **D, start from a solved no-thought model: supported.**
  - Starting from the fully trained no-thought model of the same seed, 2 of 36 runs use a thought.
  - Trained from scratch, 20 of the same 36 seeds did.
  - McNemar: 19 runs used a thought only from scratch, 1 only from the warm start, p = 2.0e-5.
- **E, cells where a fully trained no-thought model fails: holds.**
  - All three cells are zone B: fully trained no-thought accuracy is 0.86, 0.75 and 0.95.
  - All 30 latent runs use a thought.
- **F, what a used thought holds: holds.**
  - 110 of 110 R4 users are read as holding a **computed** node, f^m(x) with m ≥ 1. None is read
    as holding the start node.
  - The same holds in 103 of 103 without the partly seen cell L4 k\*=3.
  - A used thought carries the result of hops, not just a copy of the input.

## Verdicts

| arm | rule | result | value |
|---|---|---|---|
| A | init decides: p_init < .01, η²_init ≥ .5, η²_data < .25 | not met | η²_init = 0.33, p = 0.041 |
| A | data decides: the same with init and data swapped | not met | η²_data = 0.12, p = 0.73 |
| A | **verdict** | **partial: the initialisation matters but does not decide** | 70 classified runs; 3 cells with ≥ 17 |
| A | S5: users finish the curriculum faster (one-sided Mann–Whitney) | **holds** | medians 0.90 vs 1.00 of the cell median, p = 0.023 |
| B | settled if ≤ 2 of 16 change status; not settled if ≥ 5 | **settled** | 1/16 [0.01, 0.28] |
| C1 | share bypassing after stage 1: holds ≥ .90, fails < .75 | **holds** | 75/75 = 1.00 [0.95, 1.00] |
| C2 | stage-2 status equals final status: ≥ .85 split by stage 2, < .70 split later | **split later** | 36/66 = 0.55 [0.43, 0.66] |
| D | supported if ≤ 10% of warm runs use a thought and McNemar p < .05; falsified if ≥ 30% | **supported** | 2/36 = 0.06 [0.02, 0.18]; p = 2.0e-5 |
| E | zone-B use: holds ≥ .90, fails < .70 | **holds** | 30/30 = 1.00 [0.89, 1.00] |
| F | computed node ≥ 80% of users holds; start node ≥ 50% falsifies | **holds** | 110/110 = 1.00 [0.97, 1.00] |
| F | sensitivity: without L4 k\*=3 | **holds** | 103/103 = 1.00 [0.96, 1.00] |

Brackets are Wilson 95% intervals. Every arm met its "evaluable" minimum.

## Checks

- **Runs:** 199 of 199 jobs finished, with no failure and no restart (`results_r5/grid_progress.log`).
  - A: 75; B: 16; D: 36; E: 60 (30 baselines, 30 latent); F: 240 R4 models.
  - Each count equals the preregistered count.
  - Wall time 5.31 h on 4 workers, against the estimate of about 6 h.
- **Identity patch:** bitwise equal in 157 of 157 R5 latent runs.
- **Determinism:** all 16 arm-B runs replayed their R4 curriculum. Each reproduced R4's
  end-of-curriculum ISR, accuracy and curriculum length exactly (16/16).
- **Reload (arm F):** all 240 reloaded R4 models reproduced their stored accuracy exactly (240/240).
- **Tests:** the full suite was rerun after the grid: 83 passed (`results_r5/tests_post_run.log`).
- **Deviations from the prereg:** none in the runs or in the decision rules. The descriptive script
  was written after the analysis, as stated above.

## Arm A: initialisation against data order

Rows are init seeds 500–504 and columns are data seeds 500–504. 1 = uses, 0 = bypasses, · = middle or
not converged.

```
L4 k*=3               L6 k*=3               L6 k*=4
1 0 1 0 1             0 0 0 0 0             1 0 0 1 1
1 1 · 1 1             0 1 0 0 0             1 · 1 1 1
0 1 0 1 1             1 1 0 0 1             1 1 1 1 1
1 0 1 0 0             1 1 1 1 1             1 1 1 1 1
· 0 1 · 0             1 0 0 0 1             1 1 1 · 0
```

| cell | use | bypass | middle | not converged | R4, same cell, end of curriculum (use/bypass) |
|---|---|---|---|---|---|
| L4 k\*=3 | 13 | 9 | 3 | 0 | 6 / 11 |
| L6 k\*=3 | 11 | 14 | 0 | 0 | 9 / 11 |
| L6 k\*=4 | 20 | 3 | 1 | 1 | 11 / 9 |

- **Primary statistic:**
  - η²_init = 0.33, p_init = 0.041;
  - η²_data = 0.12, p_data = 0.73;
  - 10,000 within-column or within-row permutations.
  - Under the rule this is **partial**. The factor with the smaller p, the initialisation, matters
    but does not decide.
- **What the matrices show (descriptive):**
  - L6 k\*=3 is the clearest case. Init 503 uses with every data order, and init 500 bypasses with
    every data order.
  - L4 k\*=3 looks more like an interaction. Inits 500 and 503 use with data orders 500 and 502
    and bypass with 501 and 503. Init 502 does the opposite on those four.
  - L6 k\*=4 is mostly use, so it carries little information either way.
  - Use depends on the initialisation more than on the data order, but the combination still
    matters.
- **L6 k\*=4 has more users than in R4** (20/23 classified against 11/20).
  - The 25 runs of a cell share only 5 initialisations, so they are not 25 independent draws.
  - All five of these initialisations lean toward use (row shares 0.60–1.00).
- **S5 holds.** Relative to the cell median, users needed 0.90 of the median curriculum length and
  bypassers 1.00 (one-sided Mann–Whitney p = 0.023). This replicates R4's S4.
- **Curriculum length follows the initialisation (descriptive):**
  - η² of curriculum steps (divided by the cell median) over all 75 runs, same permutation scheme:
    init 0.53, p = 0.0004; data 0.06, p = 0.80;
  - for example, every L6 k\*=4 run with init 503 needed 1,500–2,250 steps, and every run with
    init 501 needed 1,000.
- **Cross-function readouts of arm-A users:**
  - 43 read as a computed node; 1 unclassified (no share reached 0.5);
  - none read as the start node.

## Arm B: a much stronger push

| run | R4 end of curriculum | ISR_any at +3k, 6k, 9k, 12k | end (full measurement) | accuracy at end |
|---|---|---|---|---|
| L4k3 s400 | use 0.991 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k3 s403 | use 0.996 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k3 s408 | use 0.991 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k3 s409 | use 0.831 | 0.806, 0.829, 0.833, 1.000 | use 1.000 | 1.000 |
| L4k3 s402 | bypass 0.003 | 0, 0, 0, 0 | bypass 0.000 | 1.000 |
| L4k3 s404 | bypass 0.000 | 0.001, 0, 0, 0 | bypass 0.000 | 1.000 |
| L4k3 s405 | bypass 0.001 | 0, 0, 0, 0 | bypass 0.000 | 1.000 |
| L4k3 s407 | bypass 0.001 | 0, 0, 0, 0.054 | **not converged** 0.050 | **0.824** |
| L4k4 s401 | use 1.000 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k4 s402 | use 0.984 | 1.000, 0.986, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k4 s403 | use 0.938 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k4 s404 | use 0.987 | 1.000, 1.000, 1.000, 1.000 | use 1.000 | 1.000 |
| L4k4 s400 | bypass 0.016 | 0.003, 0.003, 0.002, 0 | bypass 0.000 | 1.000 |
| L4k4 s406 | bypass 0.020 | 0.005, 0, 0.005, 0 | bypass 0.000 | 1.000 |
| L4k4 s407 | bypass 0.033 | 0.081, 0.092, 0.078, 0.172 | bypass 0.193 | 1.000 |
| L4k4 s411 | bypass 0.075 | 0.101, 0.059, 0.072, 0.074 | bypass 0.078 | 1.000 |

- **Verdict: settled.** 1 of 16 runs changed status.
  - That one run, L4 k\*=3 s407, kept full accuracy through 9,000 extra steps. Between 9,000 and
    12,000 it dropped to 0.82, so it ended not converged.
  - Its thoughts remained unused while accuracy dropped: ISR_any 0.05, and 81–82% of patched pairs
    kept A's own answer. Most of the rest were neither answer.
  - Constant-rate training is unstable at this learning rate. Three more runs briefly dipped
    below 0.99 at a checkpoint (lowest 0.969) and recovered by the end.
- **No run switched between using and bypassing a thought.**
- **Direction of drift (descriptive):**
  - users rose in 7 of 8 runs and fell in none (mean +0.035, Wilcoxon p = 0.016);
  - bypassers: 3 rose and 4 fell (mean +0.022, p = 0.81), all staying below 0.2;
  - pooled over the 16 runs: mean +0.029, Wilcoxon p = 0.048;
  - this matches R4's post hoc finding that intermediate scores drift toward use.
- **Conclusion:** 8 times R4's summed learning rate does not move binary use. It pushes users
  further toward use.

## Arm C: when use is decided

- **C1 holds.**
  - 75 of 75 arm-A runs bypassed their thought at the end of the one-hop stage
    (ISR_1 at k = 1 < 0.3).
  - The stage-1 measurements of arms B, D and E agree: 82 of 82 bypass.
  - Neither did the 166 one-hop latent models of Phase 1–R3. No latent model in this project has
    used its thought after a single hop.
- **C2: split later.** Among the 66 runs that mastered stage 2, converged, and were classified at
  both points, only 36 (0.55) had the same status at the end of stage 2 and at the end of the
  curriculum.

| end of stage 2 → end of curriculum | runs |
|---|---|
| bypass → bypass | 26 |
| bypass → use | 30 |
| use → use | 10 |
| middle → use | 4 |
| bypass → middle | 4 |
| use → bypass | 0 |

- **Every disagreement goes in the same direction.** Runs that bypass after two hops later start
  using a thought. No run that used a thought after two hops stopped. The reviewer's suggestion
  that the split happens at the transition from one hop to two is not supported in these cells.
- **Where eventual users first used a thought** (arm A, **not in the prereg**):
  - k\* = 3 cells: at stage 2 in 4 runs, at stage 3 (the last stage) in 20;
  - k\* = 4 cell: at stage 2 in 6, at stage 3 in 6, at stage 4 in 8;
  - across all arm-A stage boundaries, a thought that was used at one stage was never bypassed at
    the next (0 cases).
- **Stage-end status in the other arms (descriptive):**

| arm | stage 1 | stage 2 | stage 3 | stage 4 |
|---|---|---|---|---|
| B (16 replayed R4 runs) | 16 bypass | 13 bypass, 3 use | 11 bypass, 5 use | 4 bypass, 4 use |
| D (36 warm starts) | 36 bypass | 36 bypass | 35 bypass, 1 use | 11 bypass, 1 use |
| E (30 latent, L2/L3) | 30 bypass | 22 use, 7 bypass, 1 middle | 30 use | 20 use |

- In the shallow zone-B cells of arm E, use already appears at stage 2. In the deeper arm-A cells,
  it mostly appears at stage 3 or later.

## Arm D: start from a solved no-thought model

| cell | warm runs using a thought (final) | same seeds from scratch (R4) | warm accuracy before training, T = 0 / T = k (median) | curriculum steps, median warm / scratch latent / scratch baseline |
|---|---|---|---|---|
| L4 k\*=3 | 1/12 | 6/12 | 1.00 / 0.37 (0.27–0.66) | 750 / 1,125 / 1,000 |
| L6 k\*=3 | 0/12 | 6/12 | 1.00 / 0.35 (0.20–0.57) | 750 / 1,000 / 1,000 |
| L6 k\*=4 | 1/12 | 8/12 | 1.00 / 0.40 (0.33–0.97) | 1,000 / 1,500 / 2,125 |
| total | **2/36** | **20/36** | | |

- **Verdict: supported.** 2 of 36 converged warm runs use a thought.
  - The McNemar test pairs each warm run with the R4 run of the same seed.
  - 19 runs used a thought only from scratch, 1 only from the warm start; one-sided p = 2.0e-5.
- **The warm runs** that use a thought are L4 k\*=3 s403 (also a user from scratch) and L6 k\*=4
  s405 (a bypasser from scratch).
- **In L6 k\*=3, no warm run uses a thought at all.** The highest final ISR_any is 0.000.
- **The warm model had to adapt.**
  - With thoughts inserted and no training, its accuracy at k\* was 0.20–0.97 (median 0.37). It
    solved the task without thoughts.
  - It recovered fast. The curriculum was shorter for 27 of 36 warm runs and longer for none
    (median 750 against 1,250, Wilcoxon p = 3.9e-6).
  - In the k\* = 3 cells the median of 750 steps is the floor (three stages, each passed at its
    first check).
- **End of the curriculum:** 2 of 35 converged warm runs used a thought, so the result was already
  there before the 3,000 extra steps.
- **An alternative explanation is weakened by arm B.**
  - The warm runs had more total training than the scratch runs.
  - But arm B shows that more training moves users toward use, not away from it.

## Arm E: cells where thoughts are needed at full budget

| cell | fully trained baselines (10 seeds, final) | mean b | zone | latent runs using a thought | latent accuracy |
|---|---|---|---|---|---|
| L2 k\*=3 | 0.793–0.919 | 0.863 | B | 10/10 | all 1.000 |
| L2 k\*=4 | 0.671–0.780 | 0.745 | B | 10/10 | all 1.000 |
| L3 k\*=4 | 0.803–0.987 | 0.955 | B | 10/10 | all 1.000 |

- **Verdict: holds.** 30 of 30 latent runs in zone-B cells use a thought.
  - Every ISR_any is 1.000.
  - The median largest drop in accuracy when a thought is replaced by its mean is about 0.71 in
    each cell.
- **No baseline in these cells reaches 0.99**, even with the full budget and 3,000 decayed extra
  steps.
  - So R4's "no zone-B cell" came from R4's choice of cells, not from a general property of the
    task.
- **Caveat:** these are also the shallowest cells relative to the number of hops. So "needed" and
  "shallow" cannot be separated here. R4 noted the same confound for baseline error.

## Arm F: what a used thought is read as

- **Verdict: holds.** For every R4 user (110), the thought with the highest same-function ISR is read
  as a computed node (m̂ ≥ 1).
  - No user's thought is read as the start node.
  - None is unclassified.
  - Without L4 k\*=3: 103 of 103.

| thought j\* | m̂ = 1 | m̂ = 2 | m̂ = 3 |
|---|---|---|---|
| 1 | 53 | 13 | 6 |
| 2 | 11 | 4 | 0 |
| 3 | 7 | 7 | 2 |
| 4 | 0 | 6 | 1 |

- **The readouts are sharp.**
  - The share of pairs giving the m̂ answer has median 1.00 and minimum 0.67.
  - The unpatched model answered both A and B correctly on at least 0.999 of selected pairs.
- **Hops do not line up with thought positions** (descriptive).
  - m̂ = j in 59 users; m̂ > j in 19 (thought 1 already holds two or three hops); m̂ < j in 32
    (a later thought holds fewer hops than its position).
  - The used thought is not one step of a hop-per-thought chain. It is a node that the remaining
    computation continues from.
- **Agreement with the R4 probes** (highest hop decodable at ≥ 0.9 from the same thought):
  - equal in 100 of 110;
  - m̂ lower than the probe's top hop in 9;
  - higher in 1.
  - The node the model reads is nearly always the furthest node the thought linearly encodes.
- **Zone-P subset:** all 73 zone-P users are read as computed nodes.
- **R4 bypassers (123):** patching any thought leaves A's own answer in ≥ 0.9 of pairs for 117 of
  them (median of the minimum share 1.00, lowest 0.76). The "other" share is at most 0.055.
- **R5 latent runs** (same readout, descriptive): computed node in 43 of 44 arm-A users (1
  unclassified), 8/8 arm-B users, 2/2 arm-D users, 30/30 arm-E users.

## What R5 says, taken together (interpretation)

This section is interpretation, not a preregistered result.

1. **Whichever route exists first tends to persist.**
   - A model that already answers without thoughts keeps doing so when thoughts are added (D:
     2/36, against 20/36 from scratch).
   - A model that cannot answer without thoughts uses them every time (E: 30/30).
   - Once a run uses a thought, more training, even 12,000 steps at a constant learning rate,
     only strengthens it (B, C).
2. **The race is decided after the first hop, but often not at the second.**
   - Every run starts as a bypasser (C1).
   - Users appear later in deeper models:
     - stage 2 in the shallow arm-E cells;
     - mostly stage 3 or 4 in the deeper arm-A cells.
   - One reading is that use appears once the hop count outgrows what the model does in one
     forward pass. R5 did not test this.
   - Movement is one-way, from bypass to use.
3. **The seed effect is mostly the initialisation.** It matters but does not fully decide, and
   the order of the training data shows no effect.
   - The same initialisations that lean toward use also set how fast the curriculum is passed.
   - That fits R4's and R5's finding that users finish the curriculum faster.
4. **A used thought carries computation.**
   - Under a cross-function interchange, it is read as a node several hops along the chain, never
     as the start node.
   - Which node it holds matches what probes decode from it, but not the thought's position.

**Limits:**
- Every arm uses the same small synthetic task and architecture as R1–R4.
- Arm E confounds need with depth.
- Arm A's 25 runs per cell share 5 initialisations.
- The cross readout is taken at one thought per run (j\*).

## Files

- `PREREG_R5.md`: the preregistration (commit `4e3ef56`).
- `src/grid_r5.py`, `src/cross_r4.py`: the runs.
- `src/analyze_r5.py`: the decision rules. `results_r5/analysis_r5.json` holds the primary numbers.
- `src/describe_r5.py`: descriptive tables, written after the analysis.
  `results_r5/descriptive_r5.json` holds them.
- `results_r5/{A,B,D,E}/runs/*.json` and `results_r5/F_cross_r4/*.json`: one record per run.
  Logs are under `*/logs/`. Model weights (`*/models/`) are not committed.
- `results_r5/tests_pre_run.log`, `results_r5/tests_post_run.log`: the test suite before and after
  the grid.
