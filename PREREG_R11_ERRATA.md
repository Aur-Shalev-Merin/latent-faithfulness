# Errata and notes to PREREG_R11

**Written 2026-12-22 (UTC), while wave 1 was running.** The four dry runs (accuracy, timing and identity check
only) had been seen. No record of a grid run had been pushed or read by the session that wrote this.
`PREREG_R11.md` is left as approved. **No hypothesis, threshold, arm, seed or decision rule changes.** The
corrections come from a complete reading of Rizvi-Martel et al. (2026, arXiv:2604.06374 v2) by the AI
assistant and by a second, independent AI agent.

## 1. Corrections to Section 1 (prior work)

- **"Read in full" was wrong.** When the preregistration was approved, the assistant had not read pages 11–14
  (acknowledgements, references, start of the appendix) or pages 29–32 (appendix figures and tables). The
  first two corrections below come from pages 30 and 32.
- **Removing the latents is not free on the test split.** We reported only 99.0% with and 99.0% without
  latents (their Tables 2 and 10).
  - Their Figure 30 (p. 30) analyses "the 3.4% of ProsQA test examples (17/500)" that the model answers
    correctly with its latents and incorrectly without them. They say latents "may be load-bearing for a
    small subset".
  - 96.6% is 100 minus 3.4, which is probably where the 96.6% quoted in the feedback comes from (our
    inference). We wrote that the figure is not in v2. It is not printed there, but its complement is.
  - They do not reconcile the two results.
- **Their 12-layer from-scratch result is much weaker over seeds.** We quoted the runs of their Table 2
  (12 layers: 91.2% with, 34.1% without). Their Table 12 (p. 32) gives three seeds at the same width (768):

  | layers | with latents | without | gap |
  |---|---|---|---|
  | 2 | 96.0 ± 0.9 | 30.9 ± 8.4 | 65.1 ± 9.0 |
  | 4 | 96.9 ± 1.2 | 33.2 ± 25.0 | 63.7 ± 23.7 |
  | 8 | 83.4 ± 2.5 | 67.9 ± 5.5 | 15.4 ± 3.1 |
  | 12 | 71.7 ± 8.8 | 54.4 ± 23.4 | 17.3 ± 26.8 |

  - "Models trained from scratch use their latents" is therefore firm at 2 layers, less so at 4, and depends
    on the seed at 12, GPT-2's depth.
  - No three values with the mean and deviation of the 12-layer row can include 91.2.
- **Their two regimes are not scored alike.** Removal in fine-tuned models is a choice between two answers.
  From-scratch scores of 13.8% and 16.0% are far below one half, so they cannot come from the same kind of
  choice. The scoring is not stated.
- **Omitted:** they also compare from-scratch Coconut with models first trained on written chain of thought
  (CoT → Coconut, their Figure 4), and find signs of superposition in both.

## 2. What this means for the frozen rules

- **E11** calls a median drop of at most 0.02 "replicated", a limit set from the zero drop alone. If their 17
  lost problems are not offset by gains, the drop is 0.034 on the test split, and 0.021 on our 800 held-out
  problems if none is lost in validation. **"Partial" would then still be consistent with their data.** The
  rule is applied as written, and the report will say this.
- **H11a and "bypass":** a model can bypass by our rule (ISR_any < 0.3) and still rely on its thoughts for a
  few percent of problems. The report will say so.
- **Markers-only input** (`question <start> <end>`) is also our stage-0 training format, after which the model
  wrote out its reasoning steps. Greedy generation there may produce a written chain of thought. The forced
  choice, which E11 uses, is the cleaner score.

## 3. What a PC bypass would mean if PB leaves the task unsolved

Stated before any grid result. PB's dry run ended at 77.5% and PC's at 96.6% (one off-grid seed each).

- If N11 finds the pretrained start unsolved and PC bypasses (H11a supported), then **"need is sufficient for
  use", as our paper words it, fails in this setting**, and the report will say so.
- One explanation is that Coconut's curriculum teaches a better direct route than training without thoughts
  does. PC would then answer without its thoughts better than PB does, and need measured with PB would be
  need relative to PB's training. Analysis A below tests this. If PC without thoughts is no better than PB, that
  explanation fails.

## 4. Added analyses (descriptive, not preregistered, no decision rule)

Planned here before any grid result was seen. They will be labelled as added after approval.

- **A. PC without its thoughts against PB**, paired by seed: forced-choice accuracy, both input formats, at the
  end of training. Already recorded.
- **B. Which problems the thoughts decide.** From the saved final weights of PC, PN and PW: forced-choice
  correctness per problem with and without thoughts, with losses and gains counted separately, and split into
  the 300 validation and 500 test problems (their Table 10 against their Figure 30). The records hold only
  aggregate accuracy after removal. The epoch-50 weights are not kept, so this uses the final models only.
- **C. The swap test and entity readout on the problems lost** when the thoughts are removed, for comparison
  with their Figure 30, wherever a run loses at least 10.

## 5. Interim look, 2026-12-22 (added 18:30 UTC)

- At the author's request, all measures were opened with 38 of 40 grid runs finished (commit `64dd890` on
  `r11-results`). The last two runs (PN, seeds 1108 and 1109) were already running with the frozen code. Nothing
  about them, the rules or the analysis changes.
- What was seen beyond the preregistered verdicts, and is therefore **post hoc**:
  - PB, PN and PW answer the partner question (same text, another person asked about) with the same option as
    the original question almost always. PC answers about half of the partner questions correctly.
  - A rule computed from the graph that never reads the asked name (choose the option farthest from any person,
    ties split) is right on 93.8% of the 800 held-out problems.
  - PC scores as well with its thoughts removed as with them (analysis A of Section 4).
- Any further analysis of this name-blind shortcut was designed after seeing these numbers and will be
  labelled so.
