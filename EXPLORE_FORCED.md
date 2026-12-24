# Exploration: can GPT-2 learn to pass the question through a thought?

**This is exploration, not a round.** It tests no hypothesis about thought use. Status: approved by the author, and pushed
before any run.

Round 12 stopped because GPT-2 never learned its task with the name hidden from everything after the first thought. In
the small models the same manipulation worked. One difference stands out: there, a stage ended when it was mastered. In
round 12 it ended after 5 epochs, mastered or not. GPT-2 was moved on while still at chance.

Three recipes are tried, each once, on one off-grid seed (997), on round 12's task at level A:

1. **Mastery.** Round 12's arm F, but a stage ends only when it is mastered: 0.90 on 500 held-out questions, with the name
   hidden from stage 1 on.
2. **Ramp.** Also, in stage 1 the name is hidden in 10% of the examples in the first epoch, rising to 100% in the tenth.
3. **Hint.** Also, in stage 1 thought 1 is trained to predict the node that the first step leads to. Once stage 1 is
   mastered the hint is dropped, and the stage must be mastered again without it.

**Rules, fixed in advance**
- **Only accuracy is measured.** No swap test and no removal of thoughts. The script contains neither.
- A recipe **works** if it masters all five stages with the name hidden. It stops at the first stage that hits its cap (15
  epochs; 25 in stage 1).
- **The simplest recipe that works** (1 before 2 before 3) is the one a later preregistration would use. It would be fixed
  there, with new seeds, before anyone measures whether its thoughts are used after the block is lifted.
- If none works, that is reported, and no further recipe is tried without the author's decision.
- All three are reported, whatever happens.

**Cost:** at most about 6 A100-hours per recipe, less if one gets stuck early. Code: `src/explore_forced.py`,
`slurm/explore_forced.sbatch`, 5 tests in `tests/test_explore_forced.py`. Results: `results_forced/`.
