"""Launch round 9 (PREREG_R9.md). One pool of single-threaded workers; resumable (a run whose JSON exists
is skipped); longest jobs start first.

  N   no curriculum in the settings with as many layers as hops, and L5 k*=4: L2 k*=2, L3 k*=3, L4 k*=4,
      L5 k*=4, seeds 400-419 (the R4 seeds of these cells, with the same initialisation and data streams).
      Trained from scratch as R7 arm I and R8 arm K: a single stage with every batch at k* from step 0
      (--no_curriculum fixed), ended at 0.95 at k* or at 20,000 steps, then 3,000 extra steps at k* with
      the learning rate decayed to 0. Thought model (N), which logs accuracy and ISR at k* every 250 steps
      of the main phase, and no-thought model (NB).

Usage: python src/grid_r9.py [--workers 4] [--arms N NB] [--dry]
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_cell import run_name  # noqa: E402

CELLS = [(2, 2), (3, 3), (4, 4), (5, 4)]
SEEDS = list(range(400, 420))
COMMON = ["--cell_seeded", "--threads", "1", "--extra_steps", "3000", "--extra_lr_decay"]
LATENT = ["--cond", "latent"] + COMMON + ["--cross_pairs", "2000", "--stage_isr_pairs", "1000",
                                          "--isr_every", "250", "--isr_every_pairs", "500"]
# seconds per job, worst case (20,000 + 3,000 steps), from R7 and R8 per-step times; used only for ordering
EST = {"N": {(2, 2): 1100, (3, 3): 1800, (4, 4): 2300, (5, 4): 2700},
       "NB": {(2, 2): 500, (3, 3): 850, (4, 4): 1450, (5, 4): 1800}}


def n_name(L, k, s, cond="latent"):
    return run_name(L, k, cond, s, tag="nocur")


def _out(root, arm):
    return ["--out", os.path.join(root, arm, "runs"), "--model_dir", os.path.join(root, arm, "models")]


def _cell(L, k, s):
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", "nocur"]


def n_argv(root, L, k, s):
    return _cell(L, k, s) + LATENT + ["--no_curriculum", "fixed"] + _out(root, "N")


def nb_argv(root, L, k, s):
    return _cell(L, k, s) + ["--cond", "baseline"] + COMMON + ["--no_curriculum", "fixed"] + _out(root, "NB")


def jobs(root):
    """(arm, run_name, argv, est_seconds)."""
    out = []
    for L, k in CELLS:
        for s in SEEDS:
            out.append(("N", n_name(L, k, s), n_argv(root, L, k, s), EST["N"][(L, k)]))
            out.append(("NB", n_name(L, k, s, "baseline"), nb_argv(root, L, k, s), EST["NB"][(L, k)]))
    return out


def run_exists(root, arm, name):
    return os.path.exists(os.path.join(root, arm, "runs", name + ".json"))


def run_job(root, arm, name, argv):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log_dir = os.path.join(root, arm, "logs")
    os.makedirs(log_dir, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(log_dir, name + ".log"), "w") as fh:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "run_cell.py")] + argv,
                            stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    return name, rc, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--root", default=os.path.join(ROOT, "results_r9"))
    p.add_argument("--arms", nargs="+", default=["N", "NB"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    todo = sorted([j for j in all_jobs if not run_exists(a.root, j[0], j[1])], key=lambda j: -j[3])
    print(f"grid_r9: {len(all_jobs)} jobs, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
          f"{a.workers} workers", flush=True)
    if a.dry:
        for arm, name, argv, est in todo:
            print(f"  {arm} {name} ~{est:.0f}s: {' '.join(argv)}")
        return
    os.makedirs(a.root, exist_ok=True)
    prog = open(os.path.join(a.root, "grid_progress.log"), "a")
    t0, n_ok, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, a.root, arm, name, argv) for arm, name, argv, _ in todo]
        for f in as_completed(futs):
            name, rc, dt = f.result()
            n_ok += rc == 0
            n_fail += rc != 0
            line = (f"[{time.strftime('%H:%M:%S')}] {'OK  ' if rc == 0 else 'FAIL'} {name} {dt:.0f}s "
                    f"({n_ok + n_fail}/{len(todo)}, {n_fail} failed, {(time.time() - t0) / 3600:.2f} h)")
            print(line, flush=True)
            prog.write(line + "\n")
            prog.flush()
    print(f"grid_r9 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
