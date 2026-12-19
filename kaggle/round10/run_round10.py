"""Kaggle rerun of round 10 (PREREG_R10.md) of github.com/Aur-Shalev-Merin/latent-faithfulness.

This is an independent rerun on Kaggle's CPUs, not the preregistered run: the preregistered round 10 ran
on the author's machine, and its records are in results_r10/ of the repository. Training is deterministic
on one machine, but bit-for-bit equality across machines and library versions is not guaranteed, so the
two runs should agree in their counts up to a few seeds, not exactly.

Steps (all output in /kaggle/working):
  1. clone the repository at the commit that preregistered round 10 (REVISION below);
  2. run the round-10 tests and the sanity tests;
  3. retrain the 36 R4 no-thought models that arms CD and ID start from (the R4 protocol; trained models
     are not in the repository) and compare their accuracy with R4's records;
  4. run the 188 round-10 jobs on all CPUs, stopped after 11.25 hours if not done (jobs not finished by
     then leave no record and count as missing);
  5. run the round-10 analysis and print the verdicts.

Kaggle's CPU sessions have 4 cores and a 12-hour limit; the whole rerun needs about 8 hours there.
"""
import json
import os
import signal
import subprocess
import sys
import time

T0 = time.time()
DEADLINE_H = 11.25      # stop the grid here, inside Kaggle's 12-hour limit, to keep the outputs

REPO = "https://github.com/Aur-Shalev-Merin/latent-faithfulness"
REVISION = "9ae7e53c50bb"  # the commit that preregistered round 10
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("kaggle_working")
SRC = os.path.join(WORK, "latent-faithfulness")
WORKERS = os.cpu_count() or 4
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=SRC, env=ENV, **kw)


def retrain_starts():
    """R4's no-thought models of L4 k*=3, L6 k*=3, L6 k*=4, seeds 400-411, into the clone's (git-ignored)
    results_r4/models, where src/grid_r10.py looks for them. Their records go to /kaggle/working, so the
    clone's R4 records stay as published."""
    sys.path.insert(0, os.path.join(SRC, "src"))
    import grid_r10 as G
    runs = os.path.join(WORK, "results_r4_starts", "runs")
    starts = [(L, k, s) for L, k in G.CELLS for s in G.SEEDS]
    todo = [(L, k, s) for L, k, s in starts if not os.path.exists(G.warm_model(L, k, s, os.path.join(SRC, "results_r4")))]
    procs, t0 = [], time.time()
    for L, k, s in todo:
        while sum(p.poll() is None for p in procs) >= WORKERS:
            time.sleep(5)
        cmd = [sys.executable, "src/run_cell.py", "--L", str(L), "--kstar", str(k), "--cond", "baseline",
               "--seed", str(s), "--cell_seeded", "--threads", "1", "--extra_steps", "3000", "--extra_lr_decay",
               "--out", runs, "--model_dir", os.path.join(SRC, "results_r4", "models")]
        procs.append(subprocess.Popen(cmd, cwd=SRC, env=ENV, stdout=subprocess.DEVNULL))
    if any(p.wait() for p in procs):
        sys.exit("a start model failed to train")
    print(f"starts: {len(todo)} trained in {time.time() - t0:.0f}s", flush=True)
    diffs = []
    for L, k, s in todo:
        name = f"L{L}_k{k}_baseline_s{s}.json"
        mine = json.load(open(os.path.join(runs, name)))
        orig = json.load(open(os.path.join(SRC, "results_r4", "runs", name)))
        assert all(mine["config"].get(key) == v for key, v in orig["config"].items()), name   # R4 had fewer fields
        diffs.append(abs(mine["acc_at_kstar"] - orig["acc_at_kstar"]))
    if diffs:
        print(f"starts: accuracy against R4's records, largest difference {max(diffs):.4f}", flush=True)


def run_grid_until(root, deadline):
    """The grid, stopped at the deadline so that the analysis and the outputs still get saved (Kaggle keeps
    nothing from a session that hits its 12-hour limit). Unfinished jobs leave no record and count as
    missing in the analysis."""
    cmd = [sys.executable, "src/grid_r10.py", "--workers", str(WORKERS), "--root", root]
    print("+", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=SRC, env=ENV, start_new_session=True)
    try:
        p.wait(timeout=max(60, deadline - time.time()))
    except subprocess.TimeoutExpired:
        print("deadline reached: stopping the grid; unfinished jobs leave no record", flush=True)
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(30)
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)


def main():
    deadline = T0 + DEADLINE_H * 3600
    os.makedirs(WORK, exist_ok=True)
    if not os.path.isdir(SRC):
        subprocess.run(["git", "clone", "--quiet", REPO, SRC], check=True)
    sh(["git", "checkout", "--quiet", REVISION])
    sh([sys.executable, "-m", "pip", "install", "--quiet", "pytest", "scipy"])
    # the bit-for-bit hash tests pin this repository's torch version and machine; skipped here
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_r10.py", "tests/test_sanity.py", "-k", "not bit_for_bit"])
    retrain_starts()
    root = os.path.join(WORK, "results_r10")
    run_grid_until(root, deadline)
    sh([sys.executable, "src/analyze_r10.py", "--root", root])
    sh([sys.executable, "-c", "import torch, platform; print('torch', torch.__version__, 'python', platform.python_version())"])


if __name__ == "__main__":
    main()
