# Project notes for Claude Code

## What this is

A preregistered study of when small transformers use their latent ("Coconut-style") thoughts. There are
eleven rounds so far (R0–R10, 2,867 training runs). Each round has a `PREREG_R*.md`, a `REPORT_R*.md`,
code in `src/`, tests in `tests/` and results in `results_r*/`. The paper is in `paper/main.tex`. The
rules of the study come from `SPEC.md`.

## Ground rules (from SPEC.md and every preregistration)

- Never change a hypothesis, threshold, metric, seed or decision rule after seeing results.
- Report every run, failures included. No per-cell tuning.
- Seed everything. Evaluate on fresh samples.
- Stop and report if a sanity test fails.
- Before a round's first grid run, commit its preregistration and analysis code and push them to GitHub.
  The author approves each preregistration unless they say otherwise.
- Dry runs use seeds that are in no grid. From them, read only timing and convergence, never use
  measures, and disclose them in the preregistration.
- A run may be rerun only after an infrastructure failure, with the identical command, and the event is
  logged.

## Git and writing

- Commit author: Aur-Shalev-Merin. End commit messages with the attribution trailers Claude Code gives you.
- Never put model identifiers in commits, code comments or other files in the repository.
- Never use bare `git stash`.
- Open no pull request unless the author asks for one.
- Edit the paper on the `paper-draft` branch, and merge it into `main` only when the author says so.
- The paper's author block is aur.merin@gmail.com, "Independent researcher". Never write the author's
  university email address into any file, commit or external request.
- Model weights stay out of git (see `.gitignore`). Commit results as JSON and logs.

## Running on CU's Alpine cluster

This checkout may be running on Alpine, through Claude Code's Remote Control, with the author
driving it from their phone.

- **Login nodes are for light work only.** Run all training and evaluation as Slurm jobs (`sbatch`),
  never on the login node.
- **Check where you are first.** Run `hostname` and `which sbatch`. An Open OnDemand shell may land on
  a node other than a regular Alpine login node.
- **GPUs.** The GPU partitions include `aa100` (A100) and `al40` (L40), and GPU jobs must request
  `--gres=gpu:N`. The `gpu-testing` QoS allows 1 hour. Check `sinfo` and the CURC docs for the
  current names and limits.
- **Storage.** Home quotas are small. Put models, datasets, environments and the Hugging Face cache
  (`HF_HOME`) under `/projects/$USER`.
- **Remote Control** should run inside `tmux`, so it survives the browser tab closing.

## Next planned work

Round 11: GPT-2 trained with Coconut on ProsQA, on Alpine. `PREREG_R11.md` (revision 3) is a draft
awaiting the author's approval; run no grid seed (1100–1109) before it is approved. After approval, in
order (Section 6 of the prereg; `src/grid_r11.py` enforces the gates): the four dry runs
(`--wave dry`: PC and PB on seed 992, SC on 993 and 994), then wave 1, then wave 2 after the S11 gate.
