"""Launch round 6 (PREREG_R6.md): does a latent model that first learns to route the start node through
its thoughts keep using them once the direct route is opened? One pool of single-threaded workers.
Resumable: a job whose JSON exists is skipped. Longest jobs start first.

  G  thought route first. Per cell and seed, two runs in sequence:
     G1 "forced":   R4 latent protocol (curriculum + 3,000 decayed steps) with the start-node block on, so
                    x can reach the answer only through the thoughts; measured with the block on.
     G2 "released": R4 latent protocol started from the G1 model with the block off; measured with it off.
  H  control. R4 latent protocol started from the fully trained R4 latent model of the same cell and seed
     (block off throughout): the same warm start and the same amount of training as G2, without forcing.

Cells and seeds are those of R5 arm D: L4 k*=3, L6 k*=3, L6 k*=4, seeds 400-411.

Usage: python src/grid_r6.py [--workers 4] [--arms G H] [--dry]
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
PROTOCOL = ["--cond", "latent", "--cell_seeded", "--threads", "1", "--cross_pairs", "2000",
            "--extra_steps", "3000", "--extra_lr_decay", "--stage_isr_pairs", "1000"]
EST = {(4, 3): 600, (6, 3): 700, (6, 4): 900}     # seconds per G job (G1 + G2), from the dry runs


def g1_name(L, k, s):
    return run_name(L, k, "latent", s, tag="forced")


def g2_name(L, k, s):
    return run_name(L, k, "latent", s, tag="released")


def h_name(L, k, s):
    return run_name(L, k, "latent", s, tag="control")


def g1_argv(root, L, k, s):
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", "forced", "--block_start"] + PROTOCOL + [
        "--out", os.path.join(root, "G1", "runs"), "--model_dir", os.path.join(root, "G1", "models")]


def g2_argv(root, L, k, s):
    w = os.path.join(root, "G1", "models", g1_name(L, k, s) + ".pt")
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", "released", "--warm_start", w,
            "--release_check"] + PROTOCOL + [
        "--out", os.path.join(root, "G2", "runs"), "--model_dir", os.path.join(root, "G2", "models")]


def h_argv(root, L, k, s, r4=R4):
    w = os.path.join(r4, "models", run_name(L, k, "latent", s) + ".pt")
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", "control", "--warm_start", w,
            "--release_check"] + PROTOCOL + [
        "--out", os.path.join(root, "H", "runs"), "--model_dir", os.path.join(root, "H", "models")]


def jobs(root, r4=R4):
    """(arm, name, [(sub_arm, run_name, argv), ...] run in order, est_seconds)."""
    out = []
    for L, k in CELLS:
        for s in SEEDS:
            out.append(("G", g2_name(L, k, s), [("G1", g1_name(L, k, s), g1_argv(root, L, k, s)),
                                                 ("G2", g2_name(L, k, s), g2_argv(root, L, k, s))], EST[(L, k)]))
            out.append(("H", h_name(L, k, s), [("H", h_name(L, k, s), h_argv(root, L, k, s, r4))],
                        EST[(L, k)] * 0.45))
    return out


def run_exists(root, sub, name):
    return os.path.exists(os.path.join(root, sub, "runs", name + ".json"))


def run_job(root, steps):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0, rc, last = time.time(), 0, steps[-1][1]
    for sub, name, argv in steps:
        if run_exists(root, sub, name):
            continue
        log_dir = os.path.join(root, sub, "logs")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, name + ".log"), "w") as fh:
            rc = subprocess.run([sys.executable, os.path.join(HERE, "run_cell.py")] + argv,
                                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        if rc != 0:
            last = name
            break
    return last, rc, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--root", default=os.path.join(ROOT, "results_r6"))
    p.add_argument("--arms", nargs="+", default=["G", "H"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    todo = sorted([j for j in all_jobs if not run_exists(a.root, j[2][-1][0], j[2][-1][1])], key=lambda j: -j[3])
    print(f"grid_r6: {len(all_jobs)} jobs, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
          f"{a.workers} workers", flush=True)
    if a.dry:
        for arm, name, steps, est in todo:
            print(f"  {arm} {name} ~{est:.0f}s")
            for sub, n, argv in steps:
                print(f"      {sub} {n}: {' '.join(argv)}")
        return
    os.makedirs(a.root, exist_ok=True)
    prog = open(os.path.join(a.root, "grid_progress.log"), "a")
    t0, n_ok, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, a.root, steps) for _, _, steps, _ in todo]
        for f in as_completed(futs):
            name, rc, dt = f.result()
            n_ok += rc == 0
            n_fail += rc != 0
            line = (f"[{time.strftime('%H:%M:%S')}] {'OK  ' if rc == 0 else 'FAIL'} {name} {dt:.0f}s "
                    f"({n_ok + n_fail}/{len(todo)}, {n_fail} failed, {(time.time() - t0) / 3600:.2f} h)")
            print(line, flush=True)
            prog.write(line + "\n")
            prog.flush()
    print(f"grid_r6 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
