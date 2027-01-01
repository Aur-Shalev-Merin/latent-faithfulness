# When do models use their latent thoughts?

Some language models can "think" in hidden vectors instead of words: the model's last hidden state is fed back in as its
next input ([Coconut](https://arxiv.org/abs/2412.06769)). People cannot read those thoughts, so before trying to monitor
them we should know whether the model's answer depends on them at all, and what decides that.

This repository has the code, data, preregistrations and reports for the paper
**"A Working Route Persists: Training History Decides Whether Small Transformers Use Latent Thoughts They Do Not Need"**
by Aur Shalev Merin ([PDF](paper/main.pdf)).

## What we found

**Whether a model uses its thoughts depends on how it was trained, not only on whether the task needs them.** We test use by
swapping a thought between two inputs and checking whether the answer follows it.

![Share of models that use a thought, by training history](paper/figures/fig_start.png)

- **Small transformers, same 36 seeds.** 2 use a thought when training starts from a model that already solves the task without
  thoughts, 20 with our standard training, and 36 when the input first had to pass through the thoughts.
- **Pretrained GPT-2, on a synthetic task.** 11 of 12 models that were first forced to answer through their thoughts still use one
  after 20 epochs in which nothing forces them to. Of 12 matched models that were never forced, none does.
- **GPT-2 on ProsQA, Coconut's own benchmark.** All 10 models ignore their thoughts. The jump from 78% to 98% accuracy comes from
  the training curriculum: GPT-2 reaches the same 98% with every thought left out. Ablations in the original paper and later
  work had pointed the same way.

![GPT-2 swap scores after forcing stops, and accuracy without thoughts](paper/figures/fig_r14.png)

**Limits.** The models are small: 2 to 6 layers, and GPT-2 small. In the GPT-2 forcing test, 4 of 16 models never learned the forced
task and are not in the comparison, use was fading in 4 of the 12 that did, most could also answer without their thoughts, and the
thoughts did not raise accuracy. The paper lists the rest.

## The rounds

Each round was preregistered: its questions and decision rules were committed here before its first run. Every run is
reported, including failures. 2,945 models were trained in the 14 completed rounds.

| round | question | result | files |
|---|---|---|---|
| 0–3 | Are thoughts used only when the task needs them? | It looked that way, but the comparison models had been stopped too early | [0](REPORT.md) · [1](REPORT_R1.md) · [2](REPORT_R2.md) · [3](REPORT_R3.md) |
| 4 | And against fully trained comparison models? | **No:** 41% use thoughts they do not need | [plan](PREREG_R4.md) · [report](REPORT_R4.md) |
| 5 | What decides use, and what do used thoughts hold? | Starting from a solved model prevents use; used thoughts hold steps of the chain | [plan](PREREG_R5.md) · [report](REPORT_R5.md) |
| 6 | Is a thought route that is learned first kept? | Yes, 36 of 36 | [plan](PREREG_R6.md) · [report](REPORT_R6.md) |
| 7 | Does the first route still win once both work? | Yes, 35 of 36 against 2 of 36 | [plan](PREREG_R7.md) · [report](REPORT_R7.md) |
| 8–9 | What happens without a curriculum? | Use mostly follows need | [8](REPORT_R8.md) · [9](REPORT_R9.md) |
| 10 | Does Coconut's own curriculum create unneeded use? | Yes, but less than ours | [plan](PREREG_R10.md) · [report](REPORT_R10.md) |
| 11 | Does Coconut-trained GPT-2 use its thoughts on ProsQA? | No, 0 of 10 | [plan](PREREG_R11.md) · [errata](PREREG_R11_ERRATA.md) · [report](REPORT_R11.md) |
| 12 | Does forced use last in GPT-2? (first attempt) | Could not be tested: GPT-2 did not learn the forced task | [plan](PREREG_R12.md) · [report](REPORT_R12.md) |
| 13 | Do thoughts add anything to Coconut's curriculum on ProsQA? | No: 0.0 points, within half a point | [plan](PREREG_R13.md) · [report](REPORT_R13.md) |
| 14 | Does forced use last in GPT-2? (second attempt) | Mostly: 11 of 12 against 0 of 12 | [plan](PREREG_R14.md) · [report](REPORT_R14.md) |

The plans of rounds 0–3, 8 and 9 are in `PREREG.md` and `PREREG_R1.md` to `PREREG_R9.md`.

## What is where

| path | contents |
|---|---|
| `PREREG*.md`, `REPORT*.md` | the plan and the report of every round |
| `SPEC.md` | the original brief, with the ground rules of the study |
| `src/` | models, training, measures, and one `analyze_r*.py` per round |
| `results*/` | one JSON record per run, logs, and the output of the analyses (no model weights) |
| `tests/` | tests of the code and of every decision rule |
| `slurm/` | job scripts for the GPT-2 rounds |
| `paper/` | LaTeX source, figures and PDF |

## Checking the results

You need Python 3 and a few packages. No GPU is needed for anything in this section.

```bash
pip install torch numpy scipy pandas matplotlib transformers pytest
```

Recompute the verdicts of a round from its stored records. This overwrites the stored analysis, so `git status` shows at once
whether anything changed:

```bash
python src/analyze_r14.py
```

There is one such script per round: `src/analyze.py` for round 0, and `src/analyze_r1.py` to `src/analyze_r14.py`. Most take seconds;
rounds 1 and 2 take a few minutes. In January 2027 all of them reproduced the stored results exactly. Run them one at a time,
because some read the output of earlier rounds.

Train one small model from scratch, in about a minute on one CPU core:

```bash
python src/run_cell.py --L 2 --kstar 2 --cond latent --seed 0 --out my_runs --model_dir my_runs/models
```

Run the tests (about 15 minutes on one CPU core):

```bash
python -m pytest tests
```

Ten tests in `tests/test_r7.py` and `tests/test_r10.py` compare a training run with a stored fingerprint, bit for bit. They need
`torch==2.15.0` and fail with other versions.

Rounds 0 to 10 ran on CPUs. Rounds 11 to 14 need a GPU and were run on a Slurm cluster; the scripts in `slurm/` contain paths that
you would have to adapt.

## Use of AI

An AI assistant (Claude, by Anthropic) wrote the experiment and analysis code, proposed several of the rounds and their decision
rules, and drafted the reports and the paper. The author is responsible for the contents.

## Citation

```bibtex
@misc{merin2027working,
  title  = {A Working Route Persists: Training History Decides Whether Small Transformers Use Latent Thoughts They Do Not Need},
  author = {Aur Shalev Merin},
  year   = {2027},
  url    = {https://github.com/Aur-Shalev-Merin/latent-faithfulness}
}
```

## License

The code and data are under the [MIT License](LICENSE).

Questions: aur.merin@gmail.com
