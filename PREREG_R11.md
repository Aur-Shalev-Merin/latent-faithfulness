# PREREG_R11: in GPT-2 trained with Coconut on ProsQA, what decides whether the thoughts are used?

**Status: APPROVED by the author (revision 3), and committed and pushed before any R11 run, dry runs
included. No R11 run of any kind had been executed at approval.
The first draft (commit 645c946) was revised after outside feedback, which the author forwarded: the prior
work below (checked against the paper itself, which the author supplied), need measured on fully trained
no-thought models, predictions for every arm, a convergence gate for the random start, and rules for the
swap test's middle range and for the readout. The AI assistant wrote the arms, hypotheses, thresholds,
analysis and this text.**

Rounds 0–10 trained small transformers from scratch on a pointer-following task. Two parts of training
history decided whether thoughts were used where they were not needed:
- a route that already solves the whole task persists (R5, R7);
- a staged curriculum creates use (R4, R8–R10).

This round takes both questions to GPT-2 small (124M parameters) trained with Coconut on ProsQA, the setting
of Hao et al. (2024), with Coconut's data and schedule.

| arm | start | training | runs |
|---|---|---|---|
| PB | pretrained GPT-2 | no thoughts (question, then answer) | 10 |
| PC | pretrained GPT-2 | Coconut's curriculum | 10 |
| PN | pretrained GPT-2 | no curriculum: 6 thoughts from the first step | 10 |
| PW | the fully trained PB model of the same seed | Coconut's curriculum | 10 |
| SB | random initialisation | no thoughts | 10, if the SC pilot converges |
| SC | random initialisation | Coconut's curriculum | 10, if the SC pilot converges |
| SN | random initialisation | no curriculum | 10, if the SC pilot converges |

Seeds 1100–1109 in every arm, shared across arms, so that comparisons are paired by seed as in rounds 5–10.
That gives 40 runs, or 70 with the random-start arms.

## 1. Prior work, and what this round adds

- **Rizvi-Martel, Rabusseau and Mosbach (2026), "The Illusion of Superposition?" (arXiv:2604.06374 v2,
  COLM 2026; read in full for this revision).**
  - They fine-tuned GPT-2 (124M) with Coconut on ProsQA, with Coconut's settings and one seed (0), and
    evaluated it on the 300 validation problems. It scores 99.0% with its latent tokens and **99.0% with
    every latent token removed** (drop 0.0; their Tables 2 and 10). Removal is scored as a forced choice: they
    "remove all latent tokens and score both candidate completions" by log-probability.
  - Three SmolLM2 models drop by at most 1.0 point the same way.
  - Their readout projects the hidden state at each latent position through the LM head and sorts the
    normalised entity distribution into *correct next*, *wrong neighbours*, *target* (the answer) and
    *other*. In fine-tuned Coconut the target dominates from the first latent position: the model "first
    obtains the correct answer in a single forward pass, then copies it over through the latent tokens".
  - Models trained from scratch use their latents. These are GPT-2-style models with 8 heads and width 768,
    trained on a simplified ProsQA with a 40-token symbolic vocabulary and their own Coconut variant. With
    12 layers they score 91.2% with latents and 34.1% without, and with 2 layers 94.5% and 13.8%.
  - Their removal of the latents is an intervention on the input, but they do not swap latents between
    inputs. They have no curriculum ablation and no matched comparison of pretrained and random starts on the
    same data and tokenizer.
  - So a pretrained Coconut model that mostly ignores its thoughts on ProsQA is not a new finding. **This
    round does not claim the PC result as new.** It replicates it (E11, H11a) and adds what that study lacks:
    - Coconut's curriculum against none, on the same seeds (H11c);
    - a start that already answers without thoughts (H11d);
    - pretrained against random initialisation on the same data and schedule (H11e);
    - need measured on fully trained no-thought models (N11);
    - a swap test and an erase test for every model, with 10 seeds per arm.
  - Whether their removal keeps the `<start>` and `<end>` markers is not stated. E11 takes the markers-kept
    version (Coconut's input with its latent tokens deleted) as primary and reports the question-only
    version alongside.
  - The feedback, and an uncommitted revision of this draft, quoted 96.6% for the removal result (from
    search summaries of the paper); that figure is not in v2, and may come from v1, which we have not
    seen. The feedback also cited about 61.6% and 63.0% for 12-layer random-start models; no table of v2
    reports that pair. The nearest entries are width-32 models (12 layers: 61.6% with latents, 60.1%
    without; their Table 4).
- **Hao et al. (2024)** report about 97% for GPT-2 with Coconut on ProsQA, and about 77% for their no-CoT
  baseline. Following our rounds 0–4 (a baseline stopped early manufactured a need effect), that baseline is
  **not** used as a measure of need here. Need is measured with PB and SB trained to completion (Section 2).

## 2. Setup

- **Data:** ProsQA from github.com/facebookresearch/coconut (MIT license), pinned at commit `27273cb` and checked
  by SHA-256: 17,886 training, 300 validation and 500 test problems.
  - Each problem lists facts ("Every X is a Y.", "Sally is a X."), asks "Is Sally a A or B?" (Sally reaches
    exactly one of A and B) and gives 3–6 reasoning steps along the path.
  - **Held-out set: the 800 validation and test problems.** No run trains on them. Every measure in Sections
    3–5 uses all 800. During training the 300 validation problems are also used to monitor accuracy every
    5 epochs; nothing depends on that.
- **Format** (Coconut's, one thought per step): at stage k,
  `question\n <start> [thought]×k <end> steps[k+1..] ### answer <eos>`, with labels after `<end>`. From
  stage 6 on no step is written. No-thought arms use Coconut's no-CoT format, `question\n ### answer <eos>`.
- **Thoughts:** GPT-2's final hidden state (after the last layer norm) at the previous position, fed back as
  the next input embedding. Gradients flow through thoughts; no loss is put on them.
- **Training** (every arm):
  - Coconut's ProsQA settings for 50 epochs of 139 steps.
  - AdamW, learning rate 1e-4, weight decay 0.01, re-created at the start of every epoch as in Coconut's code.
  - Effective batch 128, the loss averaged as on 4 GPUs × 32.
  - GPT-2's dropout (0.1).
  - Data order is a fixed function of (seed, epoch), the same in every arm.
  - **Coconut's curriculum:** stage = min(epoch ÷ 5, 6). **No curriculum:** 6 thoughts and no written step
    from the first step.
  - **Then 10 extra epochs** at the final format (6 thoughts, or none for PB and SB), with the learning rate
    decayed linearly to 0. This is round 4's rule for fully trained models, applied to every arm so that
    thought and no-thought models are trained alike. Accuracy after the first 50 epochs is also recorded.
  - **Random initialisation:** GPT-2 small's architecture and tokenizer with Hugging Face's default
    initialisation, seeded by the run's seed, so SB, SC and SN of a seed start from the same weights.
  - **PW** starts from the final weights of the PB run of the same seed.
- **Differences from Coconut as published:**
  - bf16 autocast for training. Every measure is computed in fp32.
  - One GPU with gradient accumulation.
  - The 10 extra epochs.
  - No checkpoint selection: Coconut evaluates the checkpoint with the best validation accuracy; we measure
    the model after epoch 50 (S11, E11) and after epoch 60 (everything else).
  - Our own code. Token layouts are tested against Coconut's dataset code.

## 3. Measuring use

### The swap test

- **Pairs.** Every held-out problem asks about a person R. Its partner is the same text with R replaced, in
  the question only, by another person of the same graph who reaches the other option and not the first, so
  the partner's answer is the problem's wrong option.
  - Every problem in all three splits has such a person (checked on all 18,686 problems).
  - The two people's paths never share a node: every node on R's path leads to R's answer, which the
    partner does not reach.
  - The partner is chosen by a fixed random generator, the same in every run. Both directions are used:
    1,600 ordered (base, donor) pairs, which differ in one name.
- **Intervention.** Thought j of the donor's run replaces thought j of the base run. Later thoughts are
  recomputed, and the question still names the base's person.
- **Scoring:** a forced choice between "R is a A." and "R is a B." (R = the base's person), by the summed
  log-probability of the answer tokens. *Donor* if the donor's option wins.
- **ISR_j:** the share of donor outcomes among pairs whose clean base and clean donor runs both choose
  right. ISR_any = max over j = 1, …, 6; j\* = the argmax.
- **Chance.** The answer has two options. A model that ignores its thoughts scores near 0, because both of
  its clean runs are right and the swap changes nothing it reads. A model whose thoughts are read, and that
  follows the swapped-in thought, scores near 1. A model that is merely disrupted by a foreign thought
  scores near 0.5. So a score in the middle is ambiguous, and the erase test is reported next to it (below).
- **Generation version** (descriptive): the same swaps scored by greedy generation as donor, base or other.
  A disrupted model writes "other" answers.
- **Identity check** (sanity): patching every thought with its own value leaves the scores bitwise equal.

### The erase tests (every thought model)

- **Erase one thought:** forced-choice accuracy with thought j replaced by its mean over the held-out
  problems, for each j, and with all six replaced at once.
- **Remove all thoughts:** accuracy with the markers but no thoughts (`question\n <start> <end>`: *markers
  only*, Coconut's input with its latent tokens deleted) and with only the question (`question\n`:
  *question only*). Each is scored as a forced choice (as Rizvi-Martel et al. do) and by greedy generation.
  Recorded after epoch 50 (for E11) and at the end.

### Classification

- A thought run **uses a thought** if ISR_any > 0.7 and **bypasses** if ISR_any < 0.3 (the thresholds of
  every earlier round).
- Otherwise it is **in between**, split by the erase test:
  - **in between, erase-sensitive** if replacing thought j\* by its mean lowers forced-choice accuracy by at
    least 0.10;
  - **in between, unclear** otherwise.
  - Neither kind counts as use or as bypass in any rule below.

## 4. Readout (descriptive, no decision rule)

- **A causal readout of which node a thought holds is impossible with these pairs, and we do not attempt it.**
  - In the pointer task (round 5), the readout swapped a thought between inputs whose candidate nodes
    predicted different answers.
  - Here every node the donor's person reaches leads only to the donor's answer: if it reached the base's
    answer, so would the donor's person, and partners are chosen so that it does not.
  - So every candidate node, and every set of candidate nodes in superposition, predicts the same answer, and
    no pair survives the filter. This holds on all 1,600 held-out pairs (tested).
  - Fixing a minimum pair count would be moot.
- **Logit lens over entities**, in the manner of Rizvi-Martel et al. (exact match to their protocol
  unconfirmed). It reads the position whose output becomes thought j, after every layer (0–12), through the
  final layer norm and the LM head.
  - The distribution is restricted to the problem's concept nodes, each scored by the first token of its
    name. Nodes whose first token another concept node of the problem shares are left out.
  - Reported per thought and layer, each against an even spread: the share on nodes exactly j hops from the
    person (the frontier), on nodes within j hops, and on Rizvi-Martel et al.'s groups: the gold path's j-th
    node (*correct next*), the answer (*target*), and the other children of the path's previous node
    (*wrong neighbours*). Thought 1 corresponds to their step 0. Their figures use the last layer.
  - A thought may hold several candidate nodes at once; these shares allow that.
- No readout threshold enters any decision.

## 5. Definitions, hypotheses and decision rules

**Definitions.**
- **converged:** greedy accuracy (acc_gen) on the 800 held-out problems ≥ 0.90.
- **trained:** forced-choice accuracy ≥ 0.60 and, for thought runs, at least 100 pairs with both clean runs
  right.
- **Classifications** use trained runs. Every hypothesis needs at least 8 runs (or 8 paired seeds); otherwise
  it is **not evaluable** and the counts are reported.
- **Exact tests:** comparisons between arms are paired by seed, with an exact McNemar test on the seeds whose
  status differs. Single-arm shares get a Wilson interval and an exact binomial test against one half.

### Gates

- **Dry-run gate (before any grid run).**
  - PC and PB run once each on seed 992 (off-grid), full length, as dry runs (Section 6).
  - The grid starts only if the PC dry run converges and passes the identity check. Otherwise the code is
    fixed and this file amended first.
- **SC pilot (random start).**
  - SC runs on seeds 993 and 994 (off-grid), full length, as dry runs.
  - The random-start arms (SB, SC, SN) are run only if at least one pilot run converges.
  - If neither does, they are not run. H11e and the random-start half of N11 and H11b are then reported as
    not run, not as an effect of training history.
  - Rizvi-Martel et al.'s 12-layer, width-768 random-start models learned their simplified, symbolic ProsQA
    (91.2%). Ours must learn the natural-language version with GPT-2's tokenizer from 17,886 examples, which
    is harder to predict, so the pilot decides.
- **S11, replication and gate (PC after 50 epochs, accuracy only).**
  - **Replicated** if at least 8 of 10 PC runs converge after epoch 50; **not replicated** if at most 4 do;
    otherwise **partial**.
  - Wave 1 is PB and PC (and SB). If S11 is "not replicated", the round stops after wave 1.
  - Prediction: replicated.

### E11: the erase result inside PC (replication of Rizvi-Martel et al.)

- **Statistic:** for each PC run after epoch 50 (their setting: Coconut's training, no extra epochs), the
  drop in forced-choice accuracy when every latent token is removed (markers kept); the median over the 10
  runs. The question-only drop is reported alongside.
- **Outcome:** **replicated** if the median drop is at most 0.02 (they found 0.0 for GPT-2 and at most 0.01
  across four models); **not replicated** if it is 0.10 or more; otherwise **partial**.
- **Prediction:** replicated.

### N11: need, for each start

- **Statistic:** b = the mean final acc_gen (after the extra epochs) of the start's no-thought runs (PB or SB)
  on the 800 held-out problems. Accuracy after epoch 50 is reported alongside.
  - Rizvi-Martel et al.'s 99.0% without latents comes from a thought model with its latents removed, not from
    a model trained without thoughts, so it does not measure need.
- **Outcome, the paper's classes:**
  - **solved** if b ≥ 0.99875 (on average at most one error in 800; the paper's 0.999 cannot be resolved with
    800 problems);
  - **nearly solved** if 0.99 ≤ b < 0.99875;
  - **unsolved** if b < 0.99.
- **Prediction:** none, though Rizvi-Martel et al.'s result shows that GPT-2's weights can answer nearly every
  problem from the question alone.

### H11a (primary): PC bypasses its thoughts

- **Statistic:** the PC runs' statuses after epoch 60. Wilson interval for the share that bypasses, and the
  exact binomial test against one half.
- **Outcome:**
  - **supported** if at least 70% bypass and at most 20% use (with 10 runs: ≥ 7 bypass and ≤ 2 use);
  - **falsified** if more than 30% use (≥ 4 of 10);
  - otherwise **partial**.
- **Where the prediction comes from:** Rizvi-Martel et al.'s erase result and readout (no drop without the
  latents; the answer already readable at the first latent position). It does not follow from round 5's
  warm start. That start was a model that already solved the task, and pretrained GPT-2 does not solve
  ProsQA; our paper reports that a route solving only part of the task gives way. If N11 finds the task
  solved without thoughts, our account agrees with the prediction only in part: round 10 found Coconut's
  curriculum creates use in about a quarter of runs where thoughts are not needed.

### H11b: without a curriculum, use follows need (rounds 7–9), for each start

- **Arms:** PN (pretrained start, need from PB) and SN (random start, need from SB), each judged separately.
- **Outcome:**
  - if N11 is **solved**, predicted bypass: **supported** if at least 90% bypass, **falsified** if more than
    20% use, otherwise **partial** (round 9's rule);
  - if **unsolved**, predicted use: **supported** if at least 90% use, **falsified** if fewer than 70% use,
    otherwise **partial** (round 8's rule);
  - if **nearly solved**, no prediction, and the counts are reported.

### H11c: Coconut's curriculum against none, pretrained start (PC against PN)

- **Outcome (exactly one):**
  - **creates use:** at least 60% of PC runs use a thought and McNemar p < 0.05 (more users in PC);
  - **reduces use:** at least 60% of PN runs use one and p < 0.05 (more users in PN);
  - **no difference:** the numbers of users differ by at most 1;
  - otherwise **partial**.
- **Prediction** (from H11a and H11b together): **no difference** if N11 finds the pretrained start solved
  (both bypass); **reduces use** if unsolved (PC bypasses while PN uses); none if nearly solved.

### H11d: a start that already answers without thoughts persists (PW against PC)

- **Prediction:** PW bypasses at least as often as PC.
- **Statistic:** exact one-sided McNemar test that PC bypasses more than PW (seeds that bypass in PC but not
  in PW, against the reverse).
- **Outcome:**
  - **falsified** if p < 0.05;
  - **supported** if not falsified and PW has at least as many bypassing runs as PC, less one;
  - otherwise **partial**.
- **Ceiling:** if at least 90% of PC runs bypass, the test cannot show that the start *blocks* use, only that
  it does not create it. The report says so ("supported, at ceiling"). This is the round-5 / round-10
  warm start in a language model. If N11 finds PB short of solving ProsQA, PW's start solves only part of the
  task, and the result bears on the paper's claim about such routes.

### H11e: pretraining against random initialisation under the curriculum (PC against SC)

- **Evaluable** only if the random-start arms were run, at least 8 SC runs converged, and at least 8 seeds have
  both runs trained.
- **Outcome:**
  - **pretraining reduces use** if the two-sided McNemar p < 0.05 with more users in SC;
  - **pretraining increases use** if p < 0.05 with more users in PC;
  - otherwise **no detectable difference**.
  - With 10 seeds a difference needs 6 discordant seeds against none, or 8 against 1.
- **Prediction:** none for SC. Round 10's random-start models used a thought under Coconut's curriculum in
  9 of 36 seeds where thoughts were not needed, and nearly always where they were.

## 6. Execution

- **Where:** CU's Alpine cluster, one A100 (40 GB) per run, as Slurm jobs (`slurm/r11_run.sbatch`, launched by
  `src/grid_r11.py`). Micro-batch 32. If memory runs out, the micro-batch halves and this is logged; the loss
  weighting does not change.
- **Order:**
  1. **Dry runs:** PC and PB on seed 992; SC on 993 and 994. Each has `--dry`: its record keeps accuracy, the
     identity check and timing, and no use or erase measure is computed or written. Results go to
     `results_r11/dry/` and are reported.
  2. Dry-run gate.
  3. Wave 1: PB, PC (and SB).
  4. S11.
  5. Wave 2: PW, PN (and SC, SN).
  - `src/grid_r11.py` refuses each wave until its gate passes.
- **Resumes:** each run saves its weights and random-number states after every epoch. The optimizer is
  re-created every epoch, so nothing else is needed. A run stopped by an infrastructure failure is restarted
  with the identical command and resumes from its last finished epoch. The record lists every resume.
  - On a GPU a resumed run is equivalent to an uninterrupted one, not bitwise identical.
  - On CPU it is identical (tested).
- **Analysis:** `python src/analyze_r11.py` writes `results_r11/analysis_r11.json`.
- **Code and tests:** `src/r11_coconut.py`, `src/grid_r11.py`, `src/analyze_r11.py`, `slurm/r11_run.sbatch`.
  - `tests/test_r11.py` (41 tests, CPU, tiny GPT-2):
    - token layouts equal Coconut's for every stage and for no-CoT;
    - the cached, padded thought pass equals full recomputation;
    - batched greedy generation equals naive greedy decoding;
    - patched scores equal a naive patched pass;
    - patching changes only later thoughts; the identity check;
    - the loss equals the 4 × 32 mean for any micro-batch;
    - the learning-rate schedule and its use;
    - partners flip the answer and change only the asked name;
    - no pair can separate candidate nodes (synthetic and all 1,600 real held-out pairs);
    - the layer readout's last layer equals the thought readout; the entity groups on a hand-built graph;
    - both erase-all formats, by generation and forced choice;
    - resume equals an uninterrupted run; the optimizer is re-created every epoch;
    - PW starts from PB; the same seed gives the same random initialisation;
    - dry runs keep no use or erase measure;
    - the real data's checksums, formats and partners.
  - `tests/test_analyze_r11.py` (14 tests): every outcome of every rule, the boundary of the need classes,
    the dry-run gate, the SC pilot, S11 and the waves.
  - Both pass with transformers 4.57.6 (Alpine's version) and 5.27. The whole suite, rounds 1–11, passed on
    this draft: `results_r11/tests_draft_suite.log`.

## 7. Disclosure: what had been seen before this draft

- **All results of rounds 0–10.** In particular: R10 C 9/36 users against 0/36 without a curriculum; CD 4/36;
  C9 41/80 against 9/80; R5 arm D 2/36; R7 arm J 2 against 35. The thresholds were written knowing them. The use
  thresholds (0.7, 0.3) and the H11b rules are those of earlier rounds.
- **Published results:**
  - Hao et al. (2024): about 97% with Coconut, about 77% without thoughts.
  - Rizvi-Martel et al. (2026), v2, read in full: the results summarised in Section 1.
- **Dry runs on Alpine** (seeds 990 and 991, in no grid), before any R11 code existed, with a separate timing
  script on the `alpine` branch:
  - 50-step timing runs of pretrained GPT-2 at stages 0–6 in fp32 and bf16, without thoughts, and from random
    initialisation; a checkpoint and resume test.
  - Seen: step times, memory, training losses. Pretrained at stage 6: 7.0 → 0.1 in 50 steps; random start:
    10.8 → 1.4; without thoughts: 3.5 → 0.1.
  - No accuracy and no swap outcome was computed. A swap timing pass ran forward passes on 500 random pairs
    and discarded the outputs.
- **Data checks** (no model): formats, partners, and the impossibility of the causal readout, on every
  problem.
- **No R11 grid seed and no R11 dry run has been run.**
- **Origin:** the author asked for a GPT-2 follow-up on Alpine and approved an outline. The author then
  forwarded feedback on the first draft (prior work, need, predictions, the SC gate, the PW arm, the swap
  test's middle range, the readout). The AI assistant agreed with most of it and departed in three places:
  - H11a's prediction is attributed to Rizvi-Martel et al., not to round 5;
  - E11 is a rule on the forced-choice drop, matching their scoring, rather than a tolerance around a
    figure (96.6%) that is not in the paper's current version;
  - the causal readout is shown to be impossible rather than given a pair minimum;
  - seeds are shared across arms rather than derived per arm.
  - PW is the first draft's PD, renamed.

## 8. Compute

From the Alpine timing runs (full A100, bf16, micro-batch 32; 10 extra epochs at about 1.35 s per step for
thought models and 0.86 for no-thought models; about 15 minutes of measurement per run):

| arm | per run | runs | A100-hours |
|---|---|---|---|
| PC, PW (SC) | about 3.2 h | 20 (30) | about 64 (96) |
| PN (SN) | about 3.4 h | 10 (20) | about 34 (68) |
| PB (SB) | about 2.3 h | 10 (20) | about 23 (46) |
| dry runs | 2.3–3.2 h | 4 | about 12 |

- **About 135 A100-hours without the random-start arms, about 220 with them.**
- Wall time depends on how many GPUs Alpine gives at once.

## 9. Rules carried over

- Every run is reported, dry runs included. A run is rerun only after an infrastructure failure, with the
  identical command (which resumes it), and this is logged.
- No hypothesis, threshold, arm, seed or analysis rule changes after the first R11 grid run. Any deviation is
  reported as such. The gates above are part of the preregistration, not changes.
- If the identity check fails in any run, or the test suite fails, the round stops and this is reported.
- This file, approved by the author, is committed and pushed to the public repository before the first R11
  grid run.
