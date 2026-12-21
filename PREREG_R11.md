# PREREG_R11: in GPT-2 trained with Coconut on ProsQA, what decides whether the thoughts are used?

**Status: DRAFT for the author's review. Not approved. No R11 grid run has been executed. The arms,
hypotheses, thresholds, analysis and this text were written by the AI assistant, after the author
approved the round's outline (GPT-2 small, ProsQA, Coconut's schedule, six arms, 10 seeds each). Arm PD
was added in this draft and is new to the author.**

Rounds 0–10 trained small transformers from scratch on a pointer-following task. They found two parts of
training history that decide whether thoughts are used where they are not needed: a route that already
solves the whole task persists (R5, R7), and a staged curriculum creates use (R4, R8–R10). Language models
fine-tuned for latent reasoning often seem not to use their latent tokens. The paper's discussion offers
one explanation: a pretrained model already has a way to answer from the prompt. This round takes the
question to GPT-2 small (124M parameters) trained with Coconut on ProsQA, the setting of Hao et al. (2024),
with Coconut's own data and schedule.

| arm | start | training | runs |
|---|---|---|---|
| PC | pretrained GPT-2 | Coconut's curriculum | 10 |
| SC | random initialisation | Coconut's curriculum | 10 |
| PN | pretrained GPT-2 | no curriculum: 6 thoughts from the first step | 10 |
| SN | random initialisation | no curriculum | 10 |
| PB | pretrained GPT-2 | no thoughts (question, then answer) | 10 |
| SB | random initialisation | no thoughts | 10 |
| PD | the final PB model of the same seed | Coconut's curriculum | 10 |

Seeds 1100–1109 in every arm. 70 runs.

## 1. Why this round

- **Does the curriculum effect hold in a language model?** PC against PN, on the same seeds. In R10, Coconut's
  curriculum created use in a small model where no curriculum did not (50 against 9 of 116 seeds, in seven
  settings a no-thought model solves).
- **Does a route that already answers persist?** PD starts Coconut's curriculum from a GPT-2 that has been
  fine-tuned to answer ProsQA without thoughts (PB). This is R5's arm D and R10's arm CD in a language model.
  The paper's account says the start's route persists only if it solves the whole task, so its prediction
  depends on PB's accuracy (Section 5).
- **Does pretraining itself matter?** PC against SC. Pretrained GPT-2 does not solve ProsQA, so the account
  makes no prediction here.
- **Need.** PB and SB measure what GPT-2 does without thoughts, trained the same way for the same 50 epochs.
  Hao et al. (2024) report that GPT-2 without thoughts falls short on ProsQA (about 77%, against about 97% with
  Coconut). If our PB agrees, need in our sense is present in pretrained GPT-2, and the account predicts use
  with and without the curriculum.

## 2. Setup

- **Data:** ProsQA from github.com/facebookresearch/coconut (MIT license), pinned at commit `27273cb` and checked
  by SHA-256: 17,886 training, 300 validation and 500 test problems. Each problem lists facts ("Every X is a Y.",
  "Sally is a X."), asks "Is Sally a A or B?" (Sally reaches exactly one of A and B) and gives 3–6 reasoning
  steps along the path to the answer. Validation problems are used only to monitor training. Every measure in
  Sections 3–4 uses the 500 test problems, which no run sees during training.
- **Format** (Coconut's, with c = 1 thought per step): at stage k,
  `question\n <start> [thought]×k <end> steps[k+1..] ### answer <eos>`, with labels on everything after
  `<end>`. From stage 6 on no step is written. No-thought arms use Coconut's no-CoT format,
  `question\n ### answer <eos>`, with labels on the answer.
- **Thoughts:** a thought is GPT-2's final hidden state (after the last layer norm) at the previous position,
  fed back as the next input embedding. Gradients flow through thoughts. No loss is put on them.
- **Training** (all arms): Coconut's ProsQA settings.
  - 50 epochs of 139 steps.
  - AdamW, learning rate 1e-4, weight decay 0.01, re-created at the start of every epoch, as Coconut's code does.
  - Effective batch 128. The loss is averaged as on 4 GPUs × 32: the token mean of each block of 32, averaged
    over the 4 blocks, whatever the micro-batch.
  - GPT-2's default dropout (0.1).
  - Data order is a fixed function of (seed, epoch), the same in every arm.
  - **Coconut's curriculum:** stage = min(epoch ÷ 5, 6).
  - **No curriculum:** 6 thoughts and no written step from the first step.
  - **Random initialisation:** GPT-2 small's architecture and tokenizer, with Hugging Face's default
    initialisation seeded by the run's seed, so SC, SN and SB of a seed start from the same weights.
  - **PD** starts from the final weights of the PB run of the same seed.
- **Differences from Coconut as published:**
  - bf16 autocast for training (fp32 master weights). In the dry runs, 50 steps at stage 6 in fp32 and in bf16
    gave training losses within 0.06 of each other (mean 0.006). Every measure is computed in fp32.
  - One GPU with gradient accumulation instead of 4 GPUs (the loss weighting above is the same).
  - We measure the model after epoch 50. Coconut evaluates the checkpoint with the best validation accuracy.
  - Our own code (`src/r11_coconut.py`). Token layouts are tested against Coconut's dataset code.

## 3. Measuring use: a swap test for ProsQA

- **Pairs.** Every test problem asks about a person R. Its partner is the same text with R replaced, in the
  question only, by another person of the same graph who reaches the other option and not the first. So the
  partner's correct answer is the problem's wrong option. Every problem in all three splits has such a person
  (checked on all 18,686 problems). The partner is chosen by a fixed random generator, the same in every run.
  Both directions are used, giving 1,000 ordered (base, donor) pairs. Base and donor differ in one name.
- **Intervention.** Run the donor and record its thought j. Run the base with thought j replaced by the
  donor's (thoughts after j are recomputed; the question still names the base's person).
- **Scoring:** a forced choice between "R is a A." and "R is a B." (R = the base's person), by the summed
  log-probability of the answer tokens after `###`. Outcome *donor* if the donor's option wins.
- **ISR_j:** the share of donor outcomes among pairs whose clean base run and clean donor run both choose
  right. ISR_any = max over j = 1, …, 6, and j\* is the argmax.
- **Descriptive version:** the same swap with greedy generation, scored donor / base / other (exact match).
- **Identity check** (sanity): patching every thought with its own value leaves the forced-choice scores
  bitwise equal, in every thought run.

## 4. Other measures (every run, final model, test problems)

- **acc_gen:** greedy generation, exact match after the last `#` (Coconut's metric). This is the accuracy used
  for need and for S11.
- **acc_choice:** the forced choice between the right and the wrong option. **acc_choice_partners:** the same
  on the 500 partner problems.
- **Ablations** (descriptive): acc_choice with thought j replaced by its mean over the test problems, for each
  j and for all six at once.
- **Readout** (descriptive): the language-model head applied to thought j, restricted to the problem's concept
  nodes (each scored by the first token of its name; nodes whose first token another concept node of the
  problem shares are left out). Per thought: the share on nodes exactly j hops from the person (the frontier),
  on nodes within j hops, and on the j-th node of the gold path, each against an even spread. Coconut's
  thoughts have been read as holding several frontier nodes at once (Hao et al., 2024; Zhu et al., 2025); this
  readout allows that.
- **Training log:** the loss at every step; acc_gen on the 300 validation problems every 5 epochs (for the
  curriculum, at the end of each stage, with that stage's format).

## 5. Definitions, hypotheses and decision rules

**Definitions.**
- A run is **trained** if acc_choice ≥ 0.60 and, for thought runs, at least 100 pairs have both clean runs
  right.
- A thought run **uses a thought** if ISR_any > 0.7, **bypasses** if ISR_any < 0.3, and is **in between**
  otherwise (the thresholds of every earlier round).
- Comparisons between arms are paired by seed, over seeds at which both runs are trained. They use an exact
  McNemar test on the seeds that use a thought in one arm only. With 10 seeds, a one-sided p < 0.05 needs at
  least 5 discordant seeds, all in one direction, or 7 against 1.
- Every hypothesis needs at least 8 such seeds; otherwise it is **not evaluable** and the counts are reported.

### S11: replication and gate (PC accuracy only)

- **Rule:** **replicated** if at least 8 of the 10 PC runs reach acc_gen ≥ 0.90; **not replicated** if at most
  4 do; otherwise **partial**.
- **Gate:** wave 1 is PB, SB and PC. If S11 is "not replicated", the round stops after wave 1 and the
  implementation is investigated before anything else is run. The gate reads PC's accuracy only, not any use
  measure (`src/grid_r11.py` enforces this).
- **Prediction:** replicated (Hao et al. report about 97%).

### N11: need, for each start

- **Statistic:** the median acc_gen of PB (pretrained start) or SB (random start), against the median of PC or
  SC. Evaluable with at least 8 runs in each arm.
- **Outcome:**
  - **no-thought solves** if the no-thought median is ≥ 0.95;
  - **no-thought falls short** if it is < 0.90 and at least 0.05 below the curriculum arm's median;
  - otherwise **unclear**.
  - The outcome is marked **provisional** if the no-thought arm's median validation accuracy rose by 0.02 or
    more from epoch 40 to epoch 50 (still learning when stopped: the lesson of rounds 0–4, whose
    no-thought baselines had been stopped too early).
- **Prediction:** pretrained start, falls short (Hao et al.); random start, none.

### H11a (primary): does Coconut's curriculum create use in pretrained GPT-2?

- **Seeds:** PC and PN both trained.
- **Outcome (exactly one):**
  - **creates use:** at least 60% of PC runs use a thought and McNemar p < 0.05 (more users in PC);
  - **reduces use:** at least 60% of PN runs use a thought and p < 0.05 (more users in PN);
  - **no difference:** the numbers of users differ by at most 1;
  - otherwise **partial**.
- **The account's prediction depends on N11 for the pretrained start** (computed mechanically in
  `analyze_r11.py`):
  - if no-thought GPT-2 falls short, need is present, and the account ("need is sufficient for use, with or
    without a curriculum") predicts **no difference** (both arms mostly use);
  - if it solves the task, the curriculum effect of R4 and R8–R10 predicts **creates use**;
  - if N11 is unclear, no prediction.
- **What it means:** if need is present and PC uses while PN bypasses ("creates use"), need is not sufficient
  for use in GPT-2 without a curriculum, which would be the first exception to that part of our account.
  "No difference" with both arms using would extend the account to a language model. Both arms bypassing
  would make need, as measured, insufficient there too.

### H11b: does a start that already answers without thoughts block use?

- **Seeds:** PC and PD both trained. Evaluable only if at least 5 of them use a thought in PC (otherwise there
  is nothing to block).
- **Outcome:**
  - **route persists:** at most 2 PD users and McNemar p < 0.05 (more users in PC);
  - **route does not persist:** PD users ≥ PC users − 1;
  - otherwise **partial**.
- **The account's prediction:** **route persists** if N11 finds that no-thought GPT-2 solves ProsQA (R5: a start
  that solves the whole task persists), **route does not persist** if it falls short (R4's curriculum: a route
  that solves only part of the task gives way), and none if N11 is unclear.

### H11c: does pretraining change use under the curriculum?

- **Seeds:** PC and SC both trained.
- **Outcome:**
  - **pretraining reduces use** if the two-sided McNemar p < 0.05 with more users in SC;
  - **pretraining increases use** if p < 0.05 with more users in PC;
  - otherwise **no detectable difference**.
  - With 10 seeds this needs 6 discordant seeds against none, or 8 against 1; "no detectable difference"
    is weak evidence, and the counts are reported.
- **Prediction:** none.

## 6. Descriptive (no decision rule)

- Per arm: finished and trained runs; use / in between / bypass; ISR by thought; j\*; the generation version of
  the swap; ablations; readout; accuracies; validation curves.
- SC against SN (the curriculum from random initialisation) and PN against SN (pretraining without a
  curriculum): McNemar p, descriptive.
- Within PN and SC: whether runs that use a thought are more accurate than runs that bypass.
- Accuracy on partner problems against original problems (partners are new questions on the same graphs).

## 7. Execution

- **Where:** CU's Alpine cluster, one A100 (40 GB) per run, as Slurm array jobs (`slurm/r11_run.sbatch`, launched
  by `src/grid_r11.py`). Micro-batch 32. If memory runs out, the micro-batch halves and this is logged in the
  record; the loss weighting does not change.
- **Order:** wave 1 (PB, SB, PC), then the S11 gate, then wave 2 (PD, PN, SC, SN).
- **Resumes:** each run saves a checkpoint after every epoch. Since the optimizer is re-created every epoch, a
  checkpoint is the weights and random-number states. A run stopped by an infrastructure failure is restarted
  with the identical command and resumes from its last finished epoch; the record lists every resume. GPU
  kernels are not bitwise deterministic, so a resumed run is equivalent to an uninterrupted one, not identical
  (on CPU it is identical, which is tested).
- **Before the grid, after approval:** one dry run each of PC and PB on seed 992 (off-grid), full length, with
  `--dry`. The dry-run record keeps only accuracy, the identity check and timing; no use measure is written or
  read. If the PC dry run's acc_gen is below 0.90, or the identity check fails, the code is fixed and this
  preregistration is amended before any grid run. Both dry runs are reported.
- **Analysis:** `python src/analyze_r11.py` writes `results_r11/analysis_r11.json`.
- **Code and tests:** `src/r11_coconut.py`, `src/grid_r11.py`, `src/analyze_r11.py`, `slurm/r11_run.sbatch`.
  - `tests/test_r11.py` (34 tests, CPU, with a tiny GPT-2): token layouts equal Coconut's for every stage and
    for no-CoT; the cached, padded thought pass equals full recomputation; batched greedy generation equals
    naive greedy decoding; patched forced-choice scores equal a naive patched pass; patching changes only
    later thoughts; the identity check; the loss equals the 4 × 32 mean for any micro-batch; partners flip the
    answer and change only the asked name; resume equals an uninterrupted run; the optimizer is re-created
    every epoch; PD starts from PB; same seed gives the same random initialisation; dry runs keep no use
    measure; the real data's checksums, formats and partners.
  - `tests/test_analyze_r11.py` (12 tests): every outcome of every rule, the gate, and the job list.
  - Both files pass with transformers 4.57.6 (Alpine's version) and 5.27.
  - The whole suite, rounds 1–11 (209 tests), passed on this draft: `results_r11/tests_draft_suite.log`.

## 8. Disclosure: what had been seen before this draft

- **All results of rounds 0–10.** In particular: R10 C 9/36 users against 0/36 without a curriculum; CD 4/36;
  C9 41/80 against 9/80; R5 arm D 2/36; R7's arm J (2 against 35). Every threshold was written knowing them.
  The use thresholds (0.7, 0.3) are those of every earlier round.
- **Published results on this setting** (Hao et al., 2024): GPT-2 with Coconut reaches about 97% on ProsQA,
  without thoughts about 77%. Other work reports that the latent tokens of Coconut-style models in language
  models can often be perturbed or removed with little effect (cited in the paper).
- **Dry runs on Alpine** (seeds 990 and 991, which are in no grid), before any R11 code existed, with a separate
  timing script on the `alpine` branch:
  - 50-step timing runs of pretrained GPT-2 at every stage 0–6, in fp32 and bf16, without thoughts, and from
    random initialisation;
  - a checkpoint and resume test (40 steps).
  - Seen: step times, memory, and training losses. Pretrained at stage 6: loss 7.0 → 0.1 in 50 steps; from
    random initialisation: 10.8 → 1.4; without thoughts: 3.5 → 0.1. No accuracy and no swap outcome was
    computed. A swap-test timing pass ran the forward passes on 500 random pairs and discarded the outputs
    without comparing them to anything.
- **Data checks** (no model): question, answer and step formats, and the existence of a partner, on every
  problem of all three splits.
- **No R11 grid seed has been run.**
- **Origin:** the author asked for a GPT-2 follow-up on Alpine and approved the outline. The AI assistant
  designed the swap test, the readout, the decision rules, and arm PD, and wrote this text.

## 9. Compute

From the dry runs (full A100, bf16, micro-batch 32):

| arm | per run | runs | A100-hours |
|---|---|---|---|
| PC, SC, PD | about 2.4 h (1.0–1.35 s per step) | 30 | about 75 |
| PN, SN | about 2.6 h (1.35 s per step throughout) | 20 | about 55 |
| PB, SB | about 1.7 h (0.86 s per step) | 20 | about 35 |

- Plus evaluation (about 10 minutes per run) and the two dry runs: **about 175 A100-hours in all**.
- Wave 1 is about 70 of them.
- Wall time depends on how many GPUs Alpine gives at once.

## 10. Rules carried over

- Every run is reported. A run is rerun only after an infrastructure failure, with the identical command
  (which resumes it), and this is logged.
- No hypothesis, threshold, arm, seed or analysis rule changes after the first R11 grid run. Any deviation is
  reported as such.
- If the identity check fails in any run, or the test suite fails, the round stops and this is reported.
- This file, approved by the author, is committed and pushed to the public repository before the first R11
  grid run.
