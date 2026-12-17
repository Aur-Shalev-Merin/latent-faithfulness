"""Launch round 8 (PREREG_R8.md). One pool of single-threaded workers; resumable (a run whose JSON exists
is skipped); longest jobs start first.

  K   no curriculum where thoughts are needed. The R5 arm E cells (L2 k*=3, L2 k*=4, L3 k*=4), seeds
      600-611, trained from scratch as R7 arm I: a single stage with every batch at k* from step 0
      (--no_curriculum fixed), ended at 0.95 at k* or at 20,000 steps, then 3,000 extra steps at k* with the
      learning rate decayed to 0. Thought model (K) and no-thought model (KB); seeds 600-609 share
      initialisation and data streams with R5 arm E. The thought model logs accuracy and ISR at k* every
      250 steps of the main phase.
  M   which part of the curriculum. The R7 cells (L4 k*=3, L6 k*=3, L6 k*=4), seeds 400-411, thought model
      only, trained from scratch with a single stage in which every batch draws k ~ U{1..k*} from step 0
      (--no_curriculum mix); otherwise as K. Initialisation and data streams equal those of the R4 and R7
      arm-I runs of the same cell and seed.

Usage: python src/grid_r8.py [--workers 4] [--arms K KB M] [--dry]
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

K_CELLS = [(2, 3), (2, 4), (3, 4)]
K_SEEDS = list(range(600, 612))
M_CELLS = [(4, 3), (6, 3), (6, 4)]
M_SEEDS = list(range(400, 412))
COMMON = ["--cell_seeded", "--threads", "1", "--extra_steps", "3000", "--extra_lr_decay"]
LATENT = ["--cond", "latent"] + COMMON + ["--cross_pairs", "2000", "--stage_isr_pairs", "1000",
                                          "--isr_every", "250", "--isr_every_pairs", "500"]
# seconds per job, worst case for K (20,000 + 3,000 steps), from the timing pilot; used only for ordering
EST = {"K": {(2, 3): 1200, (2, 4): 1450, (3, 4): 1950}, "KB": {(2, 3): 550, (2, 4): 550, (3, 4): 900},
       "M": {(4, 3): 450, (6, 3): 600, (6, 4): 760}}


def k_name(L, k, s, cond="latent"):
    return run_name(L, k, cond, s, tag="nocur")


def m_name(L, k, s):
    return run_name(L, k, "latent", s, tag="nocurmix")


def _out(root, arm):
    return ["--out", os.path.join(root, arm, "runs"), "--model_dir", os.path.join(root, arm, "models")]


def _cell(L, k, s, tag):
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", tag]


def k_argv(root, L, k, s):
    return _cell(L, k, s, "nocur") + LATENT + ["--no_curriculum", "fixed"] + _out(root, "K")


def kb_argv(root, L, k, s):
    return _cell(L, k, s, "nocur") + ["--cond", "baseline"] + COMMON + ["--no_curriculum", "fixed"] + _out(root, "KB")


def m_argv(root, L, k, s):
    return _cell(L, k, s, "nocurmix") + LATENT + ["--no_curriculum", "mix"] + _out(root, "M")


def jobs(root):
    """(arm, run_name, argv, est_seconds)."""
    out = []
    for L, k in K_CELLS:
        for s in K_SEEDS:
            out.append(("K", k_name(L, k, s), k_argv(root, L, k, s), EST["K"][(L, k)]))
            out.append(("KB", k_name(L, k, s, "baseline"), kb_argv(root, L, k, s), EST["KB"][(L, k)]))
    for L, k in M_CELLS:
        for s in M_SEEDS:
            out.append(("M", m_name(L, k, s), m_argv(root, L, k, s), EST["M"][(L, k)]))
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
    p.add_argument("--root", default=os.path.join(ROOT, "results_r8"))
    p.add_argument("--arms", nargs="+", default=["K", "KB", "M"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    todo = sorted([j for j in all_jobs if not run_exists(a.root, j[0], j[1])], key=lambda j: -j[3])
    print(f"grid_r8: {len(all_jobs)} jobs, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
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
    print(f"grid_r8 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
