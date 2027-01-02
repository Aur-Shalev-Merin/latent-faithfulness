# Project notes for Claude Code

## What this is

A preregistered study of when small transformers use their latent ("Coconut-style") thoughts. There are
fourteen finished rounds (R0–R11, R13 and R14, 2,945 training runs), and one, R12, that stopped at its pilots. Each round has a `PREREG_R*.md`, a `REPORT_R*.md`,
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

- Round 11 (GPT-2 with Coconut on ProsQA) is finished: `REPORT_R11.md`, with `PREREG_R11_ERRATA.md`. It is in
  the paper (Section 8). The numbers cited from the Coconut paper were checked against its v4 PDF.
- Round 12 stopped at its pilots: `REPORT_R12.md`. Run nothing more for it. A new attempt needs a new preregistration.
- Round 13 (Coconut's curriculum without thoughts on ProsQA) is finished: `REPORT_R13.md`. Thoughts add nothing there.
- The exploration `EXPLORE_FORCED.md` is finished: recipe 2 (hide the name gradually) works. Using it to test whether
  forced thoughts persist is round 14. Run nothing more for the exploration itself.
- Round 14 is that test, and it is finished: `REPORT_R14.md`. 11 of 12 forced-first runs keep using a thought, 0 of 12 open ones
  do. Always report the limits with it: 4 of 16 forced runs got stuck, use was fading in 4, most could also answer without
  their thoughts, and the thoughts do not raise accuracy. It is the last experiment in the first arXiv version.
- Round 15 (the same 12 forced-first models trained for 90 more epochs) is APPROVED (2027-01-02): `PREREG_R15.md`. Nothing in the plan,
  the rules or the code changes once its first run has started. It reads round 14's saved models under
  `/projects/$USER/r14/models/F`: do not delete or move them. Results go to the branch `r15-results`. Until all 12 runs are
  finished, read only `python src/grid_r15.py status`; open no measure of use.
- The bit-for-bit tests in `tests/test_r7.py` and `tests/test_r10.py` need PyTorch 2.15; with 2.16 their fingerprints differ.
- Checked against their PDFs on 2026-12-30 (the sections our claims rely on, not every appendix): Dilgren and Wiegreffe,
  Aswal et al., Qiu et al., Jia et al., Park et al. and Gatmiry et al.
- Zou et al. (2602.01148) was checked on 2027-01-01 (main text and the proof of Theorem 5.1). Its "provable failure without a
  curriculum" assumes a training set made only of wrong thoughts. Do not write that our results disprove the theorem.
- The anonymous ProsQA manuscript ("The Curriculum Is the Mechanism") was read on 2027-01-02. Do not cite its corruption results by
  position: its Table A3 has accuracy at 97.0% with the last thought corrupted, and its Table A4 has 2.4%.
- The full paper at this merge is the version for arXiv (v1). It includes round 14 and the corrections made after an
  independent AI review. The workshop version has neither.
- Do not write that use never goes back to bypass: in round 7 it did during the curriculum (`src/check_reversals.py`).
- `README.md` is the public front page. Keep its numbers in line with the paper, and add the arXiv number to its first section
  and its citation once there is one.
- Before committing files from the cluster, replace the cluster username in every path with `$USER`.
