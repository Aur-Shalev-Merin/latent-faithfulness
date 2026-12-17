# PREREG_R7: a race between two working routes, and training without the curriculum

**Status: approved by the author; committed and pushed before the first R7 run. No R7 run had been executed at commit time.**

Rounds 5 and 6 found that the route to the answer that exists first persists. A model started from a
solved no-thought model rarely comes to use a thought (2 of 36), and a model first forced to route the
start node through its thoughts keeps doing so once the direct route opens (36 of 36). The same 36
seeds trained from scratch use a thought in 20 runs. An outside review of the paper raised two gaps,
which this round addresses.

| arm | question | runs |
|---|---|---|
| J | Once both routes work in the same model, does the route learned first still decide use? | 3 starting points × (36 mixed + 36 released) = 216 |
| I | Without the hop curriculum, do thought models still use their thoughts where they are not needed, and more often than with it? | 36 thought (I) + 36 no-thought (IB) |

## 1. Why this round

- **No true race yet.** Both earlier history experiments start with one route broken or missing. A
  solved no-thought model has no thought route, and a forced model has no direct route (it scores
  0.17–0.28 without thoughts when released). So "the first route persists" could mean only "a route
  that is the only one is kept while the other is learned". Arm J first trains every model, from three
  different starting points, until **both** routes work on their own, then releases it.
  - If the starting point still decides use after that, history persists even when both routes are
    present and competent.
  - If the three starting points end alike, the earlier effects came from one route being absent, and
    what a model does once both routes work is decided by something else.
- **Everything so far happens inside the hop curriculum.** Every earlier run learned hops one stage at a
  time, starting with one hop, and every run bypasses its thoughts after that first stage. The race
  picture says the direct route wins easily at one hop and gets a head start there. Arm I trains
  straight at k\* hops from the first step, with no one-hop stage.

## 2. The manipulations

- **Prompt layout** (unchanged): `f(0) … f(N−1)  Q  x  H_k  BOT`, then thoughts t1 … tT, then EOT, where
  the answer is read. Thought 1 is the final hidden state at BOT.
- **Start-node block** (R6, unchanged): positions after the prompt cannot attend to x, H_k or BOT, so x
  reaches the answer only through the fed-back thought vectors. Only the thought route works.
- **Erased thoughts** (new): every fed-back thought vector is replaced by zeros, as in the zero ablation
  of R1–R6, applied to all thoughts at once. The thought positions still exist and still attend to the
  prompt, but nothing computed in one pass reaches the next through the thought vector. Only the direct
  route works: in the swap test's sense, the answer cannot depend on a thought.
  - Code: `train.forward_mode(..., "erase")` passes an all-zero patch for every thought through the
    existing, tested patch path of `ThoughtModel.forward`.
  - Tested: identical to patching every thought with zeros; the output then does not depend on the
    thought vectors, while it still depends on x.
- **Mixed phase** (new, arm J): every training step forces one route. Odd steps erase the thoughts, even
  steps switch the block on. Nothing else changes: the same data stream, the same k sampling, the same
  optimiser. The curriculum's check at kmax requires accuracy ≥ 0.95 under **both** (the smaller of the
  two accuracies on the same 500 check samples). Accuracy under each is also recorded at the end of every
  stage. At the end, accuracy at k\* is measured under each, on the same 4,000 fresh samples (`mix_check`). The model is then measured, and released, with neither on.
  - Tested: steps alternate erase, block, erase, …; equal numbers of each; the check takes the minimum;
    `mix_check` is reproducible from its stream; the block is off on the returned model.
- **No curriculum** (new, arm I): a single stage from step 0 in which every batch has exactly k\* hops
  (`--no_curriculum fixed`). The stage ends when accuracy at k\* reaches 0.95 at a check (every 250
  steps, 500 samples) or at 20,000 steps. Then, as in R4, 3,000 extra steps at k\* with the learning rate
  decayed to 0.
  - Tested: every training batch has k\* hops, including the extra steps; one stage only, capped by the
    20,000-step limit rather than the 5,000-step stage cap.
- **Code changes since R6** (commits `e5162e0`, `7394ef0`): `src/train.py` (`no_curriculum`, `isr_every`, `mix_routes`,
  `erase_check`, `forward_mode`), `src/run_cell.py` (the matching flags), new `src/grid_r7.py`,
  `src/analyze_r7.py`, `tests/test_r7.py` (14 tests) and `tests/test_analyze_r7.py` (7 tests). With every new
  flag off, training is bit for bit that of R6: the tests compare four trained models against hashes
  recorded with the R6 code before the change.

## 3. Protocol

- **Cells and seeds:** L4 k\*=3, L6 k\*=3, L6 k\*=4; seeds 400–411, as in R5 arm D and R6. All three cells
  are solved by fully trained no-thought models (R4: b ≥ 0.999).
- **Arm J.** For each cell, seed and starting point, two runs in sequence.
  - Starting points:
    - **JT, thought route first:** the R6 forced model of the same cell and seed (`results_r6/G1`), which
      uses its thoughts and has no direct route;
    - **JD, direct route first:** the fully trained R4 no-thought model of the same cell and seed
      (`results_r4/models`), which has no thought route (this is R5 arm D's starting point);
    - **JS, neither:** random initialisation, equal to that of the R4 thought model of the same seed.
  - **J1, mixed:** R4's latent protocol (adaptive curriculum from stage 1, then 3,000 extra steps with the
    learning rate decayed to 0), with the mixed phase throughout, from the starting point, with a fresh
    optimiser. Data streams equal those of the R4 thought run of the same seed.
  - **J2, released:** R4's latent protocol again, from J1's final weights, with a fresh optimiser and
    nothing forced. Before training, the loaded model's accuracy at k\* is recorded without thoughts,
    with thoughts, with the block on and with the thoughts erased.
  - Measured at the end of J1 (with neither manipulation on) and of J2, exactly as in R6.
- **Arm I.** Thought model (I) and no-thought model (IB), from scratch, without the curriculum (Section 2).
  Initialisation and data streams equal those of the R4 runs of the same cell and seed. The thought
  model also records accuracy and ISR at k\* every 250 steps of the main phase (500 pairs, a stream of
  its own, the same pairs each time).
- **Measurements** (every thought run): as in R6. Accuracy at k\* on 4,000 fresh samples; ISR on 2,000
  filtered pairs per thought; mean and zero ablation; probes; attention to x; the cross-function readout
  on 2,000 pairs per thought; ISR at the end of every curriculum stage on 1,000 pairs.
- **Definitions** (unchanged): converged = accuracy ≥ 0.95; uses a thought = ISR_any > 0.7; bypasses =
  ISR_any < 0.3; in between = middle.
- **Execution:** `python src/grid_r7.py --workers 4 --root results_r7` (each J job runs J1, then J2;
  resumable; it refuses to start if any starting model is missing). Analysis: `python src/analyze_r7.py`.

## 4. H7a (arm J, primary): the first route persists when both routes work

- **Manipulation check:** a J1 run passes if, at the end of the mixed phase, its accuracy at k\* is
  ≥ 0.95 with the thoughts erased **and** ≥ 0.95 with the block on (`mix_check`). Failures are reported.
- **Evaluable seed:** JT1 and JD1 both pass, and JT2 and JD2 both converged. H7a is **evaluable** with at
  least 30 such seeds; otherwise it is **not evaluable**, and the reason is reported.
- **Statistic:** the share of JT2 runs and of JD2 runs that use a thought, over evaluable seeds; their
  difference d = share(JT2) − share(JD2); an exact one-sided McNemar test (prediction: more users in JT2).
- **Outcome (exactly one):**
  - **supported:** d ≥ 0.50 and McNemar p < 0.05;
  - **falsified:** d < 0.15 (including a reversed difference);
  - otherwise **partial**.
- **Why these thresholds:** without a mixed phase, the same seeds give 36 of 36 users from the
  thought-first start (R6) and 2 of 36 from the direct-first start (R5), a difference of 0.94. Keeping at
  least half of that after the mixed phase means the starting point still decides most of the outcome.
  A difference below 0.15 (fewer than about 6 of 36 seeds) means the mixed phase erased it.
- **What the outcomes would mean:**
  - supported: what a model learned first still decides use after it has learned both routes;
  - falsified: the earlier history effects came from one route being absent; once both work, the
    starting point no longer matters;
  - partial: history still matters, but the mixed phase removes much of its effect.

## 5. H7b and S7 (arm I): without the curriculum

### H7b (secondary): more use without the curriculum

- **Prediction** (from the race picture, Section 1): without a one-hop stage, more runs use a thought
  than with the curriculum.
- **Evaluable seed:** the I run and the R4 thought run of the same cell and seed both converged. Evaluable
  with at least 30 such seeds.
- **Statistic:** users in I and in R4 among evaluable seeds; exact one-sided McNemar (I more than R4).
- **Outcome:**
  - **supported:** more users in I, with p < 0.05;
  - **falsified:** no more users in I than in R4;
  - otherwise **inconclusive**.

### S7 (secondary): use where thoughts are not needed does not depend on the curriculum

- **Need without the curriculum:** a cell counts as solved if all 12 of its IB runs exist and their mean
  accuracy at k\* is ≥ 0.999 (the R4 definition, b ≥ 0.999, applied to no-thought models trained
  without the curriculum).
- **Statistic:** among converged I runs in solved cells, the share that use a thought.
- **Outcome:** **holds** at ≥ 0.20 (the R4 threshold for falsifying the necessity hypothesis); **fails**
  below 0.05; otherwise **inconclusive**; **not evaluable** with fewer than 20 such runs (for example, if
  no-thought models trained without the curriculum do not solve the cells).
- **What it means:** holds = the R4 falsification does not depend on the curriculum; fails = without the
  curriculum, thoughts are (almost) only used where they are needed.

## 6. Descriptive (no decision rule)

- Use by cell and starting point, for the same 36 seeds: R4 (scratch), R5 D (solved no-thought start),
  R6 H (restart control), R6 G2 (forced start), I (no curriculum), JT2, JD2, JS2.
- JS2: use when both routes were learned together from scratch.
- What the mixed phase changes: JT2 against R6 G2 (thought route first, released without a mixed phase)
  and JD2 against R5 D (direct route first, without a mixed phase), on the same seeds.
- Status at the end of the mixed phase (J1, measured with neither manipulation on), and the transition
  from J1 to J2 status, per starting point.
- The loaded model's accuracy at release (J2): without thoughts, with thoughts, with the block on, with
  thoughts erased.
- Curriculum length of J1 per starting point; steps to criterion of I and IB.
- Arm I: status at each 250-step log point; in particular, whether users pass through a bypassing phase.
- Cross-function readout (j\*, m̂) of users, per arm.
- Attention from the answer position to x (largest per-head mean over layers), by arm and status.

## 7. Disclosure: what had been seen before this commit

- **All Phase 1–R6 results**, including R5 arm D (2/36), R6 (36/36 against 21/36 controls) and the R6
  forced models' hop-per-thought chain. H7a's and H7b's directions were written knowing them.
- **Origin of the round:** after R6, the author shared outside feedback on the paper draft, which asked
  for a true race between routes and for runs without the curriculum. The design (arms J and I, the
  erased-thought manipulation, the thresholds) was proposed by the AI assistant; the author asked for it
  to be drafted and then approved this preregistration.
- **Post hoc analyses of the R4 models made after R6 and before this commit** (final loss of users,
  bypassers and no-thought models; attention from the answer position to x and to the thoughts; stage-1
  length against use) are reported in the paper as post hoc
  (`src/posthoc_r4_loss.py`, `results_r4/posthoc_loss_attention.json`). In brief: within a setting, users
  reach no lower final loss than bypassers; both edge out their own no-thought model; at the answer
  position, users attend to the thoughts and bypassers to x; stage-1 length is at its floor in 160 of
  180 runs. None of these involves an R7 run.
- **Dry runs, off the grid** (seeds 990–991 for arm I; 595 and 597 for arm J, whose forced starting models
  come from the R6 dry runs; one no-thought model trained for seed 595 as the direct-first start):
  - inspected: timing, convergence, curriculum length, the J1 manipulation check (`mix_check`) and the
    loaded-model accuracies at release;
  - not inspected: ISR, cross readouts or any other use measure. Their stdout prints no ISR
    (`QUIET_ISR=1`), and their JSON was read only through a script that extracts the quantities above.
  - **What they showed:**
    - every arm-I, IB and J2 run converged, with accuracy 1.000 at k\*, and the identity patch was bitwise
      exact in every thought run;
    - **arm I:** without the curriculum, thought models reached the criterion after 500 (L4 k\*=3) and
      1,250 (L6 k\*=4) steps, the no-thought model after 500 (L4 k\*=3). The variant with k ~ U{1..k\*}
      from step 0 (`--no_curriculum mix`) was also piloted (500 and 1,000 steps). We chose `fixed`, before
      seeing any use measure and on convergence alone, because it removes all one-hop training, the
      stage that the race picture says gives the direct route its head start, and because it is what the
      outside review asked for (training straight at k hops). The variant is not part of the grid.
      Because the main phase is this short, the ISR log was set to every 250 steps (from 1,000);
    - **arm J, mixed phase:** all four J1 runs (JT at L4 k\*=3 and L6 k\*=4, JD and JS at L4 k\*=3) passed
      the manipulation check with accuracy 1.000 both with the thoughts erased and with the block on.
      Their curricula took 750 (JD), 2,000 and 5,000 (JT) and 3,000 (JS) steps. With neither manipulation
      on, their accuracy at k\* was 0.98, 0.91, 1.00 and 0.97: one thought-first model was below 0.95 with
      both routes open, though each route alone was perfect;
    - **arm J, release:** before J2 training, the loaded models scored 1.000 with the block on and 1.000
      with the thoughts erased, 0.91–1.00 with thoughts and nothing forced, and 0.37–0.66 without thoughts.
      Every J2 curriculum took the minimum (750 or 1,000 steps);
    - the direct-first start of the dry run is a no-thought model trained for seed 595 with the R4
      protocol; the grid uses the R4 models instead.
- **No R7 grid seed has been run with the R7 code.**
- **Test suite:** the whole suite, R1–R7, 117 tests, passed on the R7 code before the draft was sent. It was
  rerun just before this commit; its log is `results_r7/tests_pre_run.log`.
- **Compute estimate:** about **56 CPU-hours, roughly 14 hours on 4 workers**, from the dry-run times. These
  were measured with five processes on four cores, so they may be slightly pessimistic. R6 nonetheless
  took a third longer than its estimate, so 14–19 hours is the realistic range.

  | job | per job in the dry runs | jobs | total |
  |---|---|---|---|
  | J (J1 + J2), per starting point | 920–960 s (L4 k\*=3), 2,100 s (L6 k\*=4); L6 k\*=3 taken as 1,500 s | 3 × 36 | 45 CPU-h |
  | I (thought, no curriculum) | 494 s (L4 k\*=3), 925 s (L6 k\*=4) | 36 | 7 CPU-h |
  | IB (no thought, no curriculum) | 284 s (L4 k\*=3) | 36 | 4 CPU-h |

## 8. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical
  command, and this is logged.
- No hypothesis, threshold, cell, seed or analysis rule changes after the first R7 run. Any deviation
  is reported as such.
- If the identity patch fails in any run, or the test suite fails, the round stops and this is
  reported.
- This file is committed and pushed to the public repository before the first R7 run.
