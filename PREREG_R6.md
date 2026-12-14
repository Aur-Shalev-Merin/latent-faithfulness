# PREREG_R6: does a model that learns the thought route first keep it?

**Status: approved by the author; committed and pushed before the first R6 run. No R6 run had been executed at commit time.**

Round 5 arm D started latent training from a no-thought model that already solves the task. Only 2 of
36 runs came to use a thought, against 20 of the same 36 seeds trained from scratch. That supports
"the route to the answer that exists first persists", but in one direction only. Round 6 tests the
other direction: make the thought route exist first, then open the direct route, and see whether the
model keeps using its thoughts.

| arm | question | runs |
|---|---|---|
| G | After first learning to route the start node through its thoughts, does a model keep using them once the direct route is open? | 36 forced (G1) + 36 released (G2) |
| H | Control: the same warm restart and training, without the forced first phase | 36 |

## 1. Why this round

- **Both directions are needed for the claim.** Arm D alone is also consistent with a narrower story:
  that a warm start from any trained model favours bypassing, or that a direct route, once present,
  wins whatever came first. If the first route persists in general, a model whose first route goes
  through the thoughts should keep it.
- **Either outcome changes what the paper can say.**
  - If released models keep their thoughts, the first-route effect holds in both directions.
  - If they abandon them, the effect is asymmetric: a direct route that exists first is kept, but a
    thought route is not. The paper would then have to say so.
- **The control removes one alternative.** Released models get more total training than the R4 runs
  they are compared with. R4 (S2) and R5 (arm B) found that extra training never turned a bypasser
  into a user, but arm H measures this directly, with exactly the same warm restart and training as
  arm G.

## 2. The manipulation: the start-node block

- **Prompt layout:** `f(0) … f(N−1)  Q  x  H_k  BOT`, then thoughts t1 … tT, then EOT, where the answer
  is read. Thought 1 is the final hidden state at BOT.
- **Block:** while it is on, positions after the prompt (every thought position and EOT) cannot attend
  to x, H_k or BOT. These are the only prompt positions that can carry x. The function listing and Q
  stay visible.
  - So x can reach the answer only through the fed-back thought vectors.
  - Tested: with the block on, patching thought 1 from an input B (same function, different x) makes
    the output for input A identical, bit for bit, to the output for B. In a converged forced model,
    ISR_1 therefore equals its accuracy on B: the block forces thought use by construction.
  - The later positions can still read the function, so the hops can be computed in the thoughts, as
    in naturally trained users. The block dictates that the thoughts carry the start node's chain, not
    which node each thought holds.
- **Code:** `ThoughtModel.block_start` (default off), `Config.block_start`, `run_cell.py --block_start`.
  - The flag is an attribute, not a parameter, so it is not saved with the weights.
  - With it off, training is bit for bit unchanged (tested).
  - With the block on, the cached forward equals full recompute, and the attention weights onto x, H_k
    and BOT from every later position are exactly 0 (tested).

## 3. Protocol

- **Cells and seeds:** L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411. These are the 36 seeds of R5 arm D.
  Trained from scratch in R4, 20 of them use a thought; started from a solved no-thought model in arm D,
  2 do.
- **G1, forced:**
  - R4's latent protocol (adaptive curriculum, then 3,000 extra steps with the learning rate decayed to
    0), with the block on throughout;
  - measured at the final point with the block on;
  - initialisation and data streams equal those of the R4 latent run of the same seed (`--cell_seeded`,
    as in every round since R1). Only the block differs.
- **G2, released:**
  - starts from G1's final weights with a fresh optimiser and the block off;
  - then exactly R4's latent protocol: curriculum from stage 1 with T = k thoughts, then 3,000 extra
    steps with the learning rate decayed to 0;
  - measured at the final point with the block off;
  - data streams equal those of the R4 latent run of the same seed, as in arm D.
- **H, control:**
  - starts from the final weights of the R4 latent run of the same cell and seed, with a fresh optimiser,
    block off throughout;
  - then the same protocol as G2.
  - G2 and H differ only in whether the first phase was forced.
- **Measurements** (every run): as in R5. Accuracy at k\* on 4,000 fresh samples; ISR on 2,000 filtered
  pairs per thought; mean and zero ablation; probes; attention to x; the cross-function readout on 2,000
  pairs per thought; stage-end ISR on 1,000 pairs. For G2 and H also the loaded model's accuracy at k\*
  before any training: without thoughts, with thoughts and the block off, and with thoughts and the
  block on.
- **Execution:** `python src/grid_r6.py --workers 4 --root results_r6` (each G job runs G1, then G2;
  resumable). Analysis: `python src/analyze_r6.py`.
- **Definitions** (unchanged): converged = accuracy ≥ 0.95; uses a thought = ISR_any > 0.7; bypasses =
  ISR_any < 0.3; in between = middle.

## 4. H6 (arm G): the thought route, once first, persists

- **Manipulation check:** a G1 run counts only if it converged (block on) and uses a thought
  (ISR_any > 0.7). By construction, every converged G1 run should pass. Failures are reported.
- **Evaluable seed:** G1 passes the check, G2 converged and H converged. H6 is **evaluable** with at
  least 30 such seeds. Otherwise it is **not evaluable**, and the reason is reported.
- **Primary statistic:** the share of G2 runs that use a thought, over evaluable seeds, and an exact
  one-sided McNemar test against H on the same seeds (prediction: more users in G2).
- **Outcome (exactly one):**
  - **supported:** the share is ≥ 0.90 and McNemar p < 0.05;
  - **falsified:** the share is < 0.70;
  - otherwise **partial**.
- **Why these thresholds:** from scratch these seeds use a thought in 20 of 36 runs (0.56). A share
  below 0.70 means the released runs end close to that rate, so the forced head start is mostly lost.
  0.90 mirrors arm D's "at most 10% use".
- **What the outcomes would mean:**
  - supported: the first route persists in both directions;
  - falsified: a direct route that exists first is kept, but a thought route that exists first is not;
  - partial: the forced head start helps, but does not settle the outcome.

## 5. S6 (arm H, secondary): a warm restart does not change use

- Among seeds whose H run and R4 latent run both converged, the share whose H status (use, middle or
  bypass) equals their R4 final status.
- **holds** at ≥ 0.90; **fails** below 0.75; otherwise **inconclusive**; evaluable with at least 30.
- Expected from R4 S2 (1 of 235 changed) and R5 arm B (no switch between use and bypass).

## 6. Descriptive (no decision rule)

- Use by cell and by starting point: from scratch (R4), from a solved no-thought model (R5 arm D), from
  the R4 latent model (H), from a forced model (G2).
- The loaded model's accuracy before any training, for G2 (block off and block on) and H.
- Curriculum length in G1, G2 and H.
- Stage-end status in G2: whether released runs pass through a bypassing stage.
- Cross-function readout (j\*, m̂) of G1 and G2 users, and whether G2 users keep G1's j\* and m̂.
- Attention from the answer position to x (largest per-head mean over layers), by arm and status.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R5 results**, including arm D's 2/36 and arm B's stability. H6's direction was written
  knowing them.
- **Origin of the round:** after R5 the author asked whether another run was worth doing. The design
  (a reverse of arm D, with a matched control) was proposed by the AI assistant and approved for
  drafting by the author, who then approved this preregistration.
- **Dry runs, off the grid** (seeds 595–597, one per cell, for G1 followed by G2; and one H-type run
  from the R4 latent model of L5 k\*=3 seed 400, a cell outside R6):
  - inspected: timing, convergence, and for G1 the manipulation check (ISR with the block on) and the
    loaded-model accuracy before G2 training;
  - not inspected: ISR, cross readouts or any other use measure of the G2 and H dry runs. Their
    stdout prints no ISR (`QUIET_ISR=1`), and their JSON was read only through a script that extracts
    timing, convergence and the loaded-model accuracy.
  - **What they showed:**
    - all three G1 runs converged (accuracy 1.000 with the block on), with ISR ≥ 0.997 at every
      thought. The manipulation works, and every thought, not only thought 1, ends up carrying the
      chain;
    - G1 needed 2,000 curriculum steps in each cell, most of them in the one-hop stage (1,250–1,500
      steps). The one-hop stage of a run from scratch typically takes 250;
    - the forced models with the block switched off, before any G2 training, scored 0.81, 0.90 and 1.00
      at k\* with thoughts (1.00 with the block on), and 0.18–0.26 without thoughts. So releasing the
      block disrupted two of the three models, and the third was unaffected. Where a released model is
      already perfect, nothing pushes it to change: keeping its thoughts then means not replacing them
      with the direct route during the G2 curriculum and 3,000 extra steps;
    - every G2 and H dry run converged; G2's curriculum took the minimum (750 or 1,000 steps);
    - the identity patch was bitwise exact in every dry run;
    - the H dry run was started without `--release_check`, so it has no blocked accuracy. The grid passes
      that flag to every G2 and H run.
- **No R6 grid seed has been run with the R6 code.**
- **Code changes before this commit** (all committed and pushed before it):
  - `src/model.py`: `block_start` (start-node block), off by default;
  - `src/train.py`: `block_start`, `release_check`;
  - `src/run_cell.py`: `--block_start`, `--release_check`, and `QUIET_ISR` (hides ISR from stdout);
  - new `src/grid_r6.py`, `src/analyze_r6.py`;
  - new `tests/test_r6.py` (8 tests: block off by default and not saved; cached equals recompute;
    start node reaches the answer only through the thoughts; attention onto x, H_k and BOT is 0;
    toggling is exact; identity patch exact with the block; training unchanged when off; release from a
    forced model) and `tests/test_analyze_r6.py` (5 tests: every decision rule on synthetic data, and
    an end-to-end run of the analysis on fake R6 outputs against the real R4 and R5 records).
  - the whole suite, R1–R6, 96 tests, passed on the R6 code before the draft was sent. It was rerun just
    before this commit; its log is `results_r6/tests_pre_run.log`.
- **Compute estimate:** about **15 CPU-hours, roughly 4 hours on 4 workers.** Per-job times come from the
  dry runs, with 4 runs in parallel:

  | job | per run | runs | total |
  |---|---|---|---|
  | G1 (forced) | 440–680 s | 36 | 5.8 CPU-h |
  | G2 (released) | 310–550 s | 36 | 4.4 CPU-h |
  | H (control) | about 420 s | 36 | 4.2 CPU-h |

## 8. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical
  command, and this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R6 run. Any deviation
  is reported as such.
- If the identity patch fails in any run, or the test suite fails, the round stops and this is
  reported.
- This file is committed and pushed to the public repository before the first R6 run.
