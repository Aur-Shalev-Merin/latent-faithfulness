# REPORT_R12: the test could not be run. GPT-2 did not learn to pass the question through its thoughts

Preregistration: `PREREG_R12.md` (revision 2, commit `ca17dad`), approved and pushed before any round 12 run. The round
stopped at its pilots under Section 6, at both levels. **No grid run was made, so H12a–H12d have no verdict.** Records:
`results_r12/pilot/`.

## Pilots (one run per cell; accuracy on 2,000 held-out questions; chance is 0.5)

| arm | level A, end | level B, end | end of phase 1, own format (500 questions) |
|---|---|---|---|
| F: name hidden in phase 1 | **0.500** | **0.498** | 0.500 / 0.500 |
| O: Coconut, nothing hidden | 0.998 | 1.000 | 0.988 / 0.998 |
| D: no thoughts in phase 1 | 0.997 | 1.000 | 0.988 / 0.998 |

The gate needed F and O at 0.90, and F also at 0.90 with the name hidden. All six runs finished on their first
submission, and every identity check passed. Pilots store no use measure, so none was seen.

## What went wrong in F (read from the loss curves, after the fact)

- F learned the task with written steps (0.844 and 0.940 after 5 epochs). It fell to chance once the name was hidden,
  and stayed there.
- **It lacked exactly one thing: who was asked about.** In the last format, a model that knows everything except the
  person has a loss of ln 2 per question, or 0.135 per answer token. F's loss ended at 0.14 at both levels.
- **Releasing the block did not help.** Phase 2 has no written steps. Round 11's arm PN also failed to learn from
  answers alone.
- **It is not a bug in the block or the gradients, as far as we can check.**
  - The gradient through hidden-name thoughts matches finite differences, in both library versions (now a test).
  - A tiny model trained from scratch with the same code (`src/relay_r12.py`) learned to repeat a hidden name through one thought (100%)
    and, less completely, through five (87%). With a higher learning rate it stayed at chance. So the channel can be
    learned, but learning it is fragile.
- We do not know why GPT-2 did not learn it in this schedule. The schedule gave each stage only 700 steps, and hid the
  name completely from one step to the next.

## What the pilots do suggest

- One run per level, so this is a lead, not a result: **D learned a task without a name-blind shortcut, with no thoughts,**
  by having the written steps removed stage by stage (0.988 and 0.998 at the end of phase 1). O, with thoughts, did
  no better. This agrees with round 11: the curriculum teaches GPT-2 to answer directly.
- It also means that a no-thought baseline should be trained with the same curriculum. Round 11's was not.

## What was not done

- No setting was changed after a pilot, and no third level was tried. A gentler way of introducing the block would be a
  new round with its own preregistration.
