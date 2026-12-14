# REPORT_R6: does a model that learns the thought route first keep it?

Preregistration: `PREREG_R6.md` (commit `e55aa09`), pushed to GitHub before the first R6 run.
Analysis: `src/analyze_r6.py`, which implements the preregistered rules and writes
`results_r6/analysis_r6.json`. Every verdict below comes from that file.

`src/describe_r6.py` (written after the grid finished and after the analysis had been run) adds
post hoc tables and writes `results_r6/descriptive_r6.json`. No verdict depends on it. Numbers that the
prereg does not list are marked **post hoc**.

## Short version

- **H6, the thought route, once first, persists: supported.**
  - We forced 36 models to route the start node through their thoughts (G1), lifted the block, and
    trained them again with R4's protocol (G2). All 36 released models use a thought (1.00, Wilson
    [0.90, 1.00]).
  - The control (H) restarted the R4 thought model of the same seed with the same second phase. 21 of
    36 use a thought.
  - All 15 discordant seeds favour G2: use only after the forced start. Exact one-sided McNemar
    p = 3.1 × 10⁻⁵.
- **S6, a warm restart alone does not change use: holds.** 35 of 36 controls keep their R4 status. The
  one change is a run that was in between in R4 (L4 k\*=3, seed 406) and uses a thought after the
  restart.
- **Together with R5 arm D, the first route persists in both directions** on the same 36 seeds:

  | start | use a thought |
  |---|---|
  | from a solved no-thought model (R5 arm D) | 2 / 36 |
  | from scratch (R4) | 20 / 36 |
  | from the R4 thought model, restarted (H) | 21 / 36 |
  | from a model forced to route through its thoughts (G2) | 36 / 36 |

- **What the forced route is (post hoc).** Every forced and every released model runs the chain one hop
  per thought: thought 1 is read as the start node x, thought 2 as f(x), thought 3 as f²(x), thought 4
  (with four hops) as f³(x), and the last hop is computed at the answer position. All 36 released
  models keep exactly this pattern. Naturally trained users do not look like this (R5 arm F: no
  most-used thought is read as the start node, and the node held does not follow the position).
  - The preregistered readout covers only the most-used thought, which in these models is thought 1
    (all thoughts tie at a swap score of 1.0). Read alone, it says "start node" for all 36 G1 and G2
    models. That is true of thought 1, but the later thoughts hold computed nodes.

## Verdicts

| test | rule | result | verdict |
|---|---|---|---|
| manipulation check | a G1 run counts if it converged (block on) and uses a thought | 36/36 converged, 36/36 use (median ISR₁ 1.0) | passed |
| H6 | evaluable with ≥ 30 seeds; supported if share ≥ 0.90 and McNemar p < 0.05; falsified if share < 0.70 | 36 evaluable; 36/36 = 1.00 [0.90, 1.00]; H 21/36; discordant 15 vs 0; p = 3.1 × 10⁻⁵ | **supported** |
| S6 | holds if ≥ 0.90 of seeds keep their R4 status; fails below 0.75; n ≥ 30 | 35/36 = 0.97 | **holds** |

No seed was excluded: every G1 run passed the manipulation check, and every G2 and H run converged.

## Checks

- 72 of 72 jobs finished, with no failure and no restart: 36 G jobs (G1 then G2) and 36 H jobs.
  Compute: 20.1 CPU-hours, 5.05 hours on 4 workers (the prereg estimated about 15 CPU-hours and 4 hours).
- Identity patch bitwise exact in 108 of 108 runs.
- The block was on in every G1 run and off in every G2 and H run.
- Test suite: 96 passed before the grid (`results_r6/tests_pre_run.log`) and 96 passed after it
  (`results_r6/tests_post_run.log`).
- Deviations: none in the runs or in the decision rules. `src/describe_r6.py` was written after the
  primary analysis had been run.

## H6 in detail

Seeds 400–411 in L4 k\*=3, L6 k\*=3 and L6 k\*=4: the 36 seeds of R5 arm D.

| cell | R4, from scratch | R5 D, from solved no-thought model | H, control | G2, released | G1, forced |
|---|---|---|---|---|---|
| L4 k\*=3 | 6/12 | 1/12 | 7/12 | 12/12 | 12/12 |
| L6 k\*=3 | 6/12 | 0/12 | 6/12 | 12/12 | 12/12 |
| L6 k\*=4 | 8/12 | 1/12 | 8/12 | 12/12 | 12/12 |
| total | 20/36 | 2/36 | 21/36 | 36/36 | 36/36 |

- Every released model converged, with accuracy 1.000 at k\*, a swap score (ISR_any) of 1.000, and a
  largest mean-ablation drop of 0.69–0.77 (median 0.75) **post hoc**.
- In the controls, the largest drop from erasing one thought is a median 0.71 in the 21 users and 0.000
  in every one of the 15 bypassers **post hoc**.

## Descriptive (listed in the prereg)

**The loaded model before any second-phase training** (accuracy at k\*, 4,000 samples):

| start | without thoughts | with thoughts, block off | with thoughts, block on |
|---|---|---|---|
| G2 (forced model) | 0.17–0.28, median 0.23 | 0.67–1.00, median 0.95 | 1.00 in every run |
| H (R4 thought model) | 0.22–0.68, median 0.33 | 0.998–1.00, median 1.00 | 0.34–1.00, median 0.53 |

- So the forced models had no direct route when released: without thoughts they score near chance.
  Lifting the block disrupted 19 of 36 of them (below 0.95 with thoughts), so they had to adapt. They
  adapted by keeping their thoughts.
- (Symmetrically, R5 arm D's models had no thought route when thoughts were added, and adapted by
  keeping the direct route.)

**Curriculum length** (steps to finish the curriculum, median):

- G1, forced: 2,250 (1,750–3,250). Most of it is the one-hop stage, which ends at a median of 1,500
  steps (1,000–2,250) **post hoc**. The prereg's dry runs noted that this stage typically takes 250 steps
  from scratch.
- G2, released: 750 (750–1,000). H, control: 750 (750–1,250).

**Stage-end status in G2.** All 36 released runs already use a thought at the end of the one-hop stage,
and at every later stage end (36 at stages 1–3, 12 at stage 4). From scratch, every run bypassed its
thought after the one-hop stage (R5 C1: 75/75). No released run passed through a bypassing stage.

**Cross-function readout of the most-used thought (j\*, m̂), preregistered form.**

- G1 and G2: j\* = 1 and m̂ = 0 (the start node) in all 36 runs each. G2 keeps G1's j\* and m̂ in 36 of
  36 runs.
- H users: m̂ ≥ 1 in all 21 (j1 m1: 8; j1 m2: 5; j2 m2: 2; j3 m1: 1; j3 m2: 2; j3 m3: 1; j4 m2: 2), like
  the R4 users in R5 arm F.
- j\* is the thought with the highest swap score, ties going to the first. In G1 and G2 all thoughts
  score 1.0 (median at every position), so j\* = 1 here reflects the tie, not a thought that matters
  more than the others.

**Readout of every thought (post hoc).**

| arm | users | pattern of m̂ by thought position | runs |
|---|---|---|---|
| G1 | 36 | k\*=3: 0, 1, 2 | 24 |
| | | k\*=4: 0, 1, 2, 3 | 12 |
| G2 | 36 | k\*=3: 0, 1, 2 | 24 |
| | | k\*=4: 0, 1, 2, 3 | 12 |
| H | 21 | mixed; unused thoughts are unclassified, used ones hold m̂ = 1–3 | 21 |

- The winning answer's share is at least 0.78 for every classified thought (median 1.00).
- So under the block, the models learned the textbook algorithm: copy x into the first thought, then
  apply one hop per thought, then one hop at the answer. Release did not change it in any run.

**Attention from the answer position to x** (largest per-head mean over layers, median):

| arm, status | n | median |
|---|---|---|
| G1, use | 36 | 0.000 (the block sets it to zero) |
| G2, use | 36 | 0.079 |
| H, use | 21 | 0.141 |
| H, bypass | 15 | 0.995 |

Released models attend to x at the answer position little, about as much as naturally trained users
and far less than bypassers, who read x there almost exclusively.

## What R6 says (interpretation)

- **The first route persists in both directions.** A model that solves the task directly when thoughts
  are added keeps solving it directly (R5 D: 2/36 use). A model that first routes the start node
  through its thoughts keeps doing so once the direct route is open (G2: 36/36). From scratch, where
  neither route exists at the start, the same seeds split 20/16.
- **More training is not the explanation.** The control gets the same second phase as G2 and keeps its
  R4 status in 35 of 36 seeds.
- **The persistent route need not be the one natural training finds.** The forced route is a strict
  one-hop-per-thought chain whose first thought copies the start node. Naturally trained users never
  hold the start node in their most-used thought, and their nodes do not follow the position. The
  released models keep the forced algorithm exactly, in every run.

**Limits:**

- Three cells, 12 seeds each, all solved cells with mixed use from scratch.
- The forced models had no direct route at release (accuracy without thoughts 0.17–0.28). R6 shows that
  an existing thought route is kept when a direct route becomes *possible*, not that it beats a direct
  route that already exists alongside it.
- The forced route is unusually clean and may be unusually easy to keep; a naturally acquired thought
  route was tested only through the controls, which also kept theirs.
- The design was proposed by the AI assistant after R5 and approved by the author; H6's direction was
  written knowing R5 arm D and arm B.

## Files

- `PREREG_R6.md`: the preregistration.
- `src/grid_r6.py`, `src/analyze_r6.py`: the grid and the preregistered analysis.
- `src/describe_r6.py`: post hoc descriptive tables.
- `results_r6/analysis_r6.json`, `results_r6/descriptive_r6.json`: outputs.
- `results_r6/G1`, `results_r6/G2`, `results_r6/H`: per-run records and logs (models are not committed).
- `results_r6/grid_stdout.log`, `results_r6/grid_progress.log`: grid logs.
- `results_r6/tests_pre_run.log`, `results_r6/tests_post_run.log`: test suite before and after the grid.
