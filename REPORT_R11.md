# REPORT_R11: Coconut-trained GPT-2 ignores its thoughts on ProsQA, and ProsQA can mostly be answered without reading the question

Preregistration: `PREREG_R11.md` (revision 3, commit `955c527`), approved by the author and pushed before the first
round 11 run. Corrections and additions made after approval: `PREREG_R11_ERRATA.md`. Analysis: `src/analyze_r11.py`,
which writes `results_r11/analysis_r11.json`. Every verdict comes from that file. The added shortcut analysis
(`src/posthoc_r11.py`, `results_r11/posthoc_r11.json`) is **not preregistered**.

## Short version

- **H11a (primary): GPT-2 trained with Coconut bypasses its thoughts. Supported,** 10 of 10 runs [0.72, 1.00]. The
  highest swap score is 0.003. Removing every thought changes nothing (E11, replicated).
- **Coconut's curriculum still helps a lot, but not through the thoughts.** Accuracy is 97.9% with it. It is 78.4%
  without thoughts and 78.1% with thoughts but no curriculum.
- **"Need is sufficient for use" fails here as our paper words it.** By our definition the task needs thoughts (the
  no-thought models stop at 78.4%), and no model uses them. But the curriculum models reach 98.0% with their
  thoughts removed: GPT-2 can answer directly, and the no-thought baseline did not learn how.
- **Three comparisons are not evaluable** (H11b for PN, H11c, H11d). The swap test needs pairs in which a question and
  its twin are both answered correctly, and PN and PW have only 30–62 of them (100 needed).
- **Not preregistered: most of these models hardly read who is asked about.** Asked about another person in the same
  text, PB, PN and PW give the same option 93–94% of the time. A rule that never reads the name is right on 94% of the
  held-out problems. PC does read it, but not reliably.

## Verdicts

| question | result | verdict |
|---|---|---|
| S11: accuracy after Coconut's 50 epochs | 10/10 PC runs at 0.90 or more (0.959–0.976) | replicated |
| E11: removing all thoughts after 50 epochs | median drop −0.0006 | replicated |
| N11: does GPT-2 without thoughts solve ProsQA? | mean 0.784 (0.769–0.808) | unsolved |
| **H11a (primary): PC bypasses** | 10 bypass, 0 use, 0 in between | **supported** |
| H11b: PN follows need | 0 of 10 runs have 100 usable pairs | not evaluable |
| H11c: curriculum against none | as above | not evaluable |
| H11d: PB start against the pretrained start | 0 of 10 PW runs have 100 usable pairs | not evaluable |
| H11e: pretrained against random start | the two pilots reached 0.526 and 0.541 | not run |

## The four arms

Means over 10 seeds, on 800 held-out problems (range in brackets). "Twin": the same text, asked about another
person, with the opposite answer.

| arm | accuracy | thoughts removed | twin accuracy |
|---|---|---|---|
| PC: Coconut's curriculum | 0.979 [0.975, 0.986] | 0.980 | 0.521 |
| PW: the same, started from PB | 0.830 [0.819, 0.856] | 0.830 | 0.169 |
| PN: thoughts, no curriculum | 0.781 [0.764, 0.795] | 0.781 | 0.216 |
| PB: no thoughts | 0.784 [0.769, 0.808] | – | 0.217 |

- **Rizvi-Martel et al.'s two results.** They report no loss without latents (their Table 10), but also 17 of 500 test
  problems answered correctly only with them (their Figure 30). Our 10 PC runs lose 5 answers and gain 8 in 5,000
  test answers. This agrees with their table, not their figure.
- **The start (descriptive).** PW had the same curriculum and data as PC, but stays at 0.82–0.86 in every seed, where
  every PC run is at 0.975 or more. A start that solves only part of the task appears to persist, which our paper says
  such routes do not do. PW also had more training in total, so other explanations are open.
- **PN and PW do not use their thoughts either** (descriptive): removing them changes accuracy by less than 0.001 on
  average.

## Do the models read who is asked about? (not preregistered)

Designed after an interim look at 38 of 40 runs. The reading of the main number was fixed before the analysis was run
(errata, Section 6). The name-blind rule picks the option farther from the graph's people.

| share right, mean over 10 runs | questions | PC | PW | PN | PB |
|---|---|---|---|---|---|
| originals, rule right | 703 | 0.986 | 0.870 | 0.821 | 0.820 |
| **twins, rule wrong, answer 3+ hops away** | 133 | **0.762** | 0.374 | 0.439 | 0.437 |
| twins, rule wrong, answer 1–2 hops away | 570 | 0.408 | 0.071 | 0.118 | 0.123 |
| pairs, rule tied: both twins right | 94 | 0.802 | 0.061 | 0.035 | 0.062 |

- **PC is "mixed"** by the reading fixed in advance (0.90 or more: mostly reads the name; 0.50 or less: mostly the
  shortcut): 0.762 [0.722, 0.842].
- **PC does search the graph for the person asked about,** in most cases: it answers both twins correctly on 80% of the
  pairs where the shortcut cannot help. But it still leans on the shortcut, and fails most on answers closer than any
  in training. So 98% overstates how well it does the task.
- **The other three arms almost never answer both twins correctly** (3–7% of pairs 3 or more hops away).

## Checks

- 40 of 40 grid runs and 4 dry runs finished on their first submission. No resume, no memory event.
- The identity check passed in all 30 thought runs and the 3 dry runs with thoughts.
- All runs used the approved code (`955c527`). The added analysis reproduced every recorded answer on the originals
  (0 differences in 40 models).
- **Gradients (checked after the round):** the gradient that reaches the question through a fed-back thought matches
  finite differences, with transformers 5.27 and 4.57.6. The bypass is not caused by blocked gradients.

## Deviations and disclosures

- At the author's request, all measures were opened when 38 of the 40 runs had finished. The last two were running
  with frozen code. Nothing changed.
- When the preregistration was approved, its account of Rizvi-Martel et al. was incomplete and it wrongly said the paper
  had been read in full. Both are corrected in the errata.
- When the preregistration was written we did not know of two projects with related claims: "The Curriculum Is the
  Mechanism", which credits Coconut's ProsQA accuracy to its curriculum, and a repository that reports a proximity
  shortcut in ProsQA. We have read only summaries of them. Neither our bypass result nor the existence of a shortcut
  should be presented as new.
- Records and logs were copied to `main` with the cluster username removed from paths.
