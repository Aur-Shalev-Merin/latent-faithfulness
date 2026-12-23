# PREREG_R12: can training history alone make GPT-2 use its thoughts?

**Status: DRAFT, revision 2, for the author's approval. The author agreed to the design of revision 1. The
training, measurement and analysis code is now written and tested. Nothing has been trained, pilots included.
The AI assistant wrote the design, the code and this text at the author's request.**

In rounds 6 and 7, small models that first learned to answer *through* their thoughts kept using them after
the direct route was opened (36 of 36 and 35 of 36 seeds). Models that first learned the direct route did not
start (2 of 36, twice). In round 11, pretrained GPT-2 trained with Coconut ignored its thoughts in 10 of 10
runs. This round asks whether the first result carries over: does forcing the question through the thoughts
**early in training** make GPT-2 rely on them **after the force is removed**?

All arms start from the same pretrained weights, see the same problems, and end with the same training. They
differ only in what was allowed during the first part of training.

| arm | phase 1 (45 epochs, Coconut's curriculum) | phase 2 (20 epochs, the same for all) | runs |
|---|---|---|---|
| **F** forced first | with thoughts; the name asked about is hidden from everything after the first thought | open: 5 thoughts, nothing hidden | 10 |
| **O** open | with thoughts; nothing hidden (Coconut as published) | open | 10 |
| **D** direct first | without thoughts: written steps are dropped stage by stage, nothing replaces them | open | 10 |

Seeds 1200–1209 in every arm, paired by seed. 30 runs.

## 1. Why this round

- **It turns an observation into a cause.** Published work, and round 11, show that fine-tuned language
  models often ignore their latent thoughts. We have not found a study that makes one use them by changing
  only its training history. The search was repeated for this revision, with the same result. It relied on
  search summaries, not full papers, so it cannot rule such a study out.
  - The closest work found: Coconut's own runs without its curriculum (Hao et al., 2024); a control that mixes the
    curriculum's stages (arXiv:2606.12689); use measured along training (arXiv:2607.06648); and a project that
    credits the curriculum, not the thoughts, for Coconut's ProsQA accuracy ("The Curriculum Is the Mechanism").
- **Either answer is useful.**
  - If F keeps using its thoughts, there is a simple recipe for thoughts that matter, and our toy result holds
    in a language model.
  - If F drops them, a route through the thoughts does not persist in GPT-2 as it does in our small models, and
    the paper has to say so.
- **ProsQA cannot carry this test.** In round 11, a rule that never reads the name asked about was right on
  94% of the problems, and most models behaved as if they followed such a rule (found after the fact).

## 2. The task

`src/r12_data.py` generates problems in ProsQA's style and vocabulary. Two of ProsQA's 17 names, Fae and Wren,
are left out: they take two GPT-2 tokens and the others one, so the position of every later token would give
away part of the name.

- **Two people per graph.** Each reaches exactly one of two options, by a single path. Both paths have the same
  number of hops (3, 4 or 5, in proportions 40/40/20). Dead ends and unreachable nodes are drawn without regard
  to the person.
- **Every graph is asked about both people,** with opposite answers. Any rule that ignores the name is
  therefore right exactly half the time.
- **Size** (level A): 22 nodes and 36 facts (ProsQA averages 23 and 36).
- **Two changes to the text,** needed for the block below:
  - the name comes last ("Between zumpus and jompus, which one is Carol?"), so no earlier token depends on it;
  - the answer is the option alone (`### zumpus`).
- **Fresh problems every epoch:** 8,960 new graphs, or 17,920 questions (140 steps at batch 128). The stream
  depends on the seed and epoch and is the same in every arm. Nothing can be memorised.
- **Held-out set:** 1,000 graphs (2,000 questions) from a generator seed that is never used for training.
- **Checked on the data alone** (4,000 graphs per level):

  | rule | level A | level B |
  |---|---|---|
  | name-blind: the option's in-degree, or its place in the text | 0.500 | 0.500 |
  | person and option mentioned closer together in the text | 0.504 | 0.501 |
  | option closer to the person when arrows are ignored | 0.648 | 0.688 |

  The last rule reads the name and is a real but weak shortcut. It cannot reach the 0.90 needed below.
- **Level B** (used only if the pilots fail, Section 6): 16 nodes, 24 facts, 3 or 4 hops.

## 3. The manipulation

- **The block (arm F, phase 1, from stage 1 on).** The name, everything after it, and `<start>` are hidden from
  every later position: thoughts 2–5, `<end>`, the written steps and the answer.
  - `<start>` itself sees the full question, and its output is thought 1. So who is asked about can reach the
    answer only through the thoughts. The facts and the two options stay visible, so the search can continue
    after thought 1.
  - This is round 6's block, moved to a language model.
  - At stage 0 there are no thoughts, so nothing is blocked. The replaced steps are the only written text that
    contains the name.
  - Tested as in round 6: with the block on, giving a question its twin's thought 1 produces the twin's output
    exactly, bit for bit. With the block off, it does not.
- **Phase 1:** Coconut's curriculum. Stage k = min(epoch ÷ 5, 5): the first k written steps are replaced by k
  thoughts (F, O) or simply removed (D, the "direct route" control).
- **Phase 2:** 20 epochs with 5 thoughts, no written steps and nothing hidden. The learning rate is constant for
  10 epochs, then decays linearly to 0 over 10.
- **Everything else as in round 11:** GPT-2 small, AdamW re-created every epoch, learning rate 1e-4, weight decay
  0.01, batch 128 weighted as 4 × 32, bf16 training and fp32 measurement.
- **O is F's control** for total training and for the restart, because every epoch already restarts the
  optimizer.

## 4. Measures (held-out set, nothing hidden, end of training unless stated)

- **Accuracy:** greedy exact match. Because twins have opposite answers, a model above 0.90 must read the name:
  it answers both twins correctly on at least 80% of graphs.
- **Use:** the swap test of round 11. A question's thought j is replaced by its twin's, in both directions
  (2,000 pairs), and scored by forced choice among pairs whose clean runs are both right. A model **uses a
  thought** if ISR_any > 0.7 and **bypasses** if ISR_any < 0.3.
- **Removal:** accuracy with every thought removed, and with each thought replaced by its mean.
- **The node swap: do thoughts carry steps, or just the answer?** This is the causal readout that ProsQA did not
  allow.
  - The donor is the same question about the same graph with two labels exchanged: the j-th nodes of the two
    paths. Both runs have the same question and the **same** correct answer.
  - But the donor's j-th node leads, in the base graph, to the **other** option. So the model answers with the
    other option only if the swapped thought is read as that intermediate node and the search goes on from it.
    A thought that carries the answer, or the name, gives no change.
  - Reported for every thought and every j. The node-swap score of a model is the highest rate, over thoughts and
    j, of the other option among pairs whose clean runs are both right (at least 100 pairs per entry).
  - Tested on ideal answerers: a thought that holds the name or the answer scores 0, and one that holds the
    current step scores 1.
  - **Control** (descriptive): the donor's graph has the labels of two nodes off both paths exchanged instead. This
    shows how often a foreign thought alone upsets the answer.
- **Timing** (monitoring only): accuracy at the end of every stage, and ISR and accuracy at the end of phase 1 and
  after every 2 epochs of phase 2, on the first 500 held-out questions.
- **Identity check:** patching each thought with itself changes nothing, bit for bit.

## 5. Hypotheses and decision rules

A run is **converged** if its accuracy is at least 0.90 at the end and at least 100 swap pairs have both clean
runs right. Statuses use converged runs. Each comparison needs at least 8 seeds converged in both arms;
otherwise it is **not evaluable**. Tests are exact McNemar tests, paired by seed.

### H12a (primary): forced first, GPT-2 keeps using its thoughts (F against O)

- **supported:** at least 70% of F runs use a thought, and one-sided p < 0.05 for more users in F than in O;
- **falsified:** at most 30% of F runs use a thought;
- **use without forcing:** at least 70% of F runs and at least 70% of O runs use one;
- otherwise **partial**.
- **Prediction:** supported. It rests on rounds 6 and 7 only. Round 11 is a reason for doubt: GPT-2 answered
  directly although thoughts were available from early in training.

### H12b: the first route decides, in both directions (F against D)

- **supported:** the share of users is at least 0.50 higher in F than in D, with one-sided p < 0.05;
- **falsified:** the difference is below 0.15;
- otherwise **partial**. (Round 7's rule.)
- **Prediction:** supported.

### H12c: Coconut as published bypasses its thoughts, also without the shortcut (O)

- **supported:** at least 70% of O runs bypass and at most 20% use; **falsified:** more than 30% use; otherwise
  **partial**. (Round 11's H11a.)
- **Prediction:** supported, as in round 11.

### H12d: F's thoughts carry steps, not only the answer

- **Evaluable** if at least 5 converged F runs use a thought.
- **supported:** at least 70% of those runs have a node-swap score above 0.5; **falsified:** at most 30%;
  otherwise **partial**.
- **Prediction:** none. The block forces the *name* through the thoughts. A model could also work out the answer
  at `<start>` and pass it along. "Uses its thoughts" would then be true, but the thoughts would be a relay, not
  reasoning. **If H12a holds and H12d is falsified, the paper must say exactly that.**

### Descriptive

- When use fades or appears in phase 2. Accuracy on longer problems (6 and 7 hops), by arm and by use. Logit-lens
  readout as in round 11. D's accuracy at the end of phase 1, which shows whether a direct route can be learned
  at all on this task.

## 6. Pilots and gates (off-grid seed 995; accuracy, identity check and timing only)

1. One full-length pilot each of F, O and D at level A. Their records keep no use measure.
2. **The grid starts at level A** if both F and O converge, and F also reaches 0.90 with the block on at the end
   of phase 1. Otherwise the three pilots are repeated once at **level B** (seed 996), under the same rule.
3. If level B fails too, **the round stops** and this is reported: the test could not be run.
4. D is run in the grid only if its pilot converges at the chosen level. Otherwise H12b is reported as not run.
5. No other setting is changed after a pilot. All pilots are reported.

### Code and tests

- `src/r12.py` (training and measures), `src/analyze_r12.py` (every rule above), `src/grid_r12.py` (launcher; it
  refuses the grid until a level's pilots pass, and level B until level A has finished and failed),
  `slurm/r12_run.sbatch`.
- 32 tests: `tests/test_r12_data.py` (6), `tests/test_r12.py` (15), `tests/test_analyze_r12.py` (11). Besides the
  block and the node swap above, they check: the cached pass against a full recomputation with an explicit mask;
  generation against teacher forcing; the loss for any micro-batch; an interrupted run against an uninterrupted
  one; that training problems never use the held-out seeds; that pilots store no use measure; GPT-2's own
  tokenizer; and every outcome of every rule and gate.
- They pass with transformers 4.57.6 (Alpine's version) and 5.27. The whole suite passed on this revision:
  `results_r12/tests_draft_suite.log`.

## 7. Compute

Estimated from round 11's timings (1.0–1.35 s per step): about 3.3 hours per run on one A100, with measurement.

| | runs | A100-hours |
|---|---|---|
| pilots | 3 (6 if level B is needed) | 10–20 |
| grid | 30 | about 100 |

At round 11's pace (4 GPUs at once), the grid takes about a day.

## 8. What had been seen before this draft

- All results of rounds 0–11, including round 11's use measures and the post hoc shortcut finding. Round 12 was
  designed because of them.
- No model has been trained on this task, and no pretrained model has been evaluated on it. The tests use tiny
  random models. Only the data checks of Section 2 were run.
- The thresholds are those of earlier rounds: 0.7 and 0.3 for use, round 7's rule for H12b, round 11's for H12c.

## 9. Limits known in advance

- One model, one synthetic task, 10 seeds: a difference needs at least 5 seeds against none.
- F needs its block to be learnable. If GPT-2 cannot learn the task that way, the pilots stop the round.
- The question wording differs from ProsQA, so accuracies are not comparable with published ones.
- D and O also differ from F in what the written steps could see during phase 1, not only in the final answer.
- Use here means the answer depends on the thoughts. It does not mean that they help accuracy.

## 10. Rules carried over

- Every run is reported, pilots included. Reruns only after an infrastructure failure, with the identical command,
  and logged.
- No hypothesis, threshold, arm, seed or rule changes after the first grid run.
- If the identity check or the test suite fails, the round stops.
- The final version, approved by the author, is committed and pushed with its code before the first pilot.
