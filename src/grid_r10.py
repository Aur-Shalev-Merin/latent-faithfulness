"""Launch round 10 (PREREG_R10.md). One pool of single-threaded workers; resumable (a run whose JSON exists
is skipped); longest jobs start first.

Coconut's curriculum (Hao et al., 2024) in the toy task, at a fixed number of hops k*. Stage s = 0..k*:
the first s written reasoning steps f^1(x)..f^s(x) are replaced by s thoughts, and the model writes the
rest, f^(s+1)(x)..f^k*(x), then the answer. Stage 0 is written chain of thought; stage k* is the standard
thought model of every earlier round. A stage ends when generated answers at that stage reach 0.95 (500
samples, checked every 250 steps) or after 5,000 steps; at most 25,000 steps in all; then 3,000 extra steps
at stage k* with the learning rate decayed to 0. Use and need are measured on the final model exactly as in
R4-R9.

  C    Coconut's curriculum from random initialisation (that of the R4 thought model of the same cell and
       seed): L4 k*=3, L6 k*=3, L6 k*=4, seeds 400-411 (the seeds of R5 arm D, R6, R7 and R8 arm M).
  CD   the same, started from the fully trained R4 no-thought model of the same cell and seed.
  C9   the same as C, in R9's cells: L2 k*=2, L3 k*=3, L4 k*=4, L5 k*=4, seeds 400-419.
  ID   no curriculum, started from the same no-thought model as CD: R7 arm I's protocol (a single stage
       with every batch at k*, ended at 0.95 or 20,000 steps; 3,000 extra steps; accuracy and ISR at k*
       every 250 steps) from CD's start. With C, CD and R7 arm I it completes a 2 x 2: curriculum (Coconut's
       or none) by start (random or the solving no-thought model), same cells and seeds.

Usage: python src/grid_r10.py [--workers 4] [--arms C CD C9 ID] [--dry]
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

R4 = os.path.join(ROOT, "results_r4")
CELLS = [(4, 3), (6, 3), (6, 4)]
SEEDS = list(range(400, 412))
C9_CELLS = [(2, 2), (3, 3), (4, 4), (5, 4)]
C9_SEEDS = list(range(400, 420))
COMMON = ["--cond", "latent", "--coconut", "--cell_seeded", "--threads", "1", "--extra_steps", "3000",
          "--extra_lr_decay", "--max_steps", "25000", "--max_stage_steps", "5000",
          "--cross_pairs", "2000", "--stage_isr_pairs", "1000"]
# seconds per job, from the dry runs (seed 990); used only to start the longest jobs first
EST = {(2, 2): 220, (3, 3): 350, (4, 3): 450, (4, 4): 550, (5, 4): 670, (6, 3): 620, (6, 4): 790}
TAGS = {"C": "coconut", "CD": "coconutwarm", "C9": "coconut", "ID": "nocurwarm"}
ID_ARGS = ["--cond", "latent", "--no_curriculum", "fixed", "--cell_seeded", "--threads", "1", "--extra_steps", "3000",
           "--extra_lr_decay", "--cross_pairs", "2000", "--stage_isr_pairs", "1000", "--isr_every", "250",
           "--isr_every_pairs", "500"]


def c_name(L, k, s, arm="C"):
    return run_name(L, k, "latent", s, tag=TAGS[arm])


def warm_model(L, k, s, r4=R4):
    return os.path.join(r4, "models", run_name(L, k, "baseline", s) + ".pt")


def _out(root, arm):
    return ["--out", os.path.join(root, arm, "runs"), "--model_dir", os.path.join(root, arm, "models")]


def argv_for(root, arm, L, k, s, r4=R4):
    a = ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", TAGS[arm]] + (ID_ARGS if arm == "ID" else COMMON)
    if arm in ("CD", "ID"):
        a += ["--warm_start", warm_model(L, k, s, r4)]
    return a + _out(root, arm)


def jobs(root, r4=R4):
    """(arm, run_name, argv, est_seconds)."""
    out = []
    for arm, cells, seeds in (("C", CELLS, SEEDS), ("CD", CELLS, SEEDS), ("C9", C9_CELLS, C9_SEEDS),
                              ("ID", CELLS, SEEDS)):
        for L, k in cells:
            for s in seeds:
                est = EST[(L, k)] * (0.85 if arm == "ID" else 1)
                out.append((arm, c_name(L, k, s, arm), argv_for(root, arm, L, k, s, r4), est))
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
    p.add_argument("--root", default=os.path.join(ROOT, "results_r10"))
    p.add_argument("--arms", nargs="+", default=["C", "CD", "C9", "ID"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    missing = sorted({argv[argv.index("--warm_start") + 1] for _, _, argv, _ in all_jobs
                      if "--warm_start" in argv and not os.path.exists(argv[argv.index("--warm_start") + 1])})
    if missing:
        sys.exit(f"grid_r10: {len(missing)} warm-start models missing, e.g. {missing[0]}")
    todo = sorted([j for j in all_jobs if not run_exists(a.root, j[0], j[1])], key=lambda j: -j[3])
    print(f"grid_r10: {len(all_jobs)} jobs, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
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
    print(f"grid_r10 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
