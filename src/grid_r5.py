"""Launch round 5 (PREREG_R5.md). Five arms, one job list, one pool of single-threaded workers.
Resumable: a job whose JSON exists is skipped. Longest jobs start first.

  A  seed split: latent, 3 cells x 5 init seeds x 5 data seeds, measured at the end of the curriculum
  B  long push: R4 runs replayed, then 12,000 extra steps at constant learning rate, ISR every 3,000
  D  warm start: R4 latent protocol (curriculum + 3,000 decayed steps) started from the fully trained R4
     baseline of the same cell and seed
  E  hard cells: L2 k*=3, L2 k*=4, L3 k*=4, both conditions, R4 protocol (3,000 extra steps, decayed)
  F  cross-function interchange on the saved R4 latent models (no training), one job per cell

Usage: python src/grid_r5.py [--workers 4] [--arms A B D E F] [--dry]
"""
import argparse
import json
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
COMMON = ["--cell_seeded", "--threads", "1", "--cross_pairs", "2000"]

A_CELLS = [(4, 3), (6, 3), (6, 4)]
A_SEEDS = list(range(500, 505))
B_CELLS = [(4, 3), (4, 4)]
B_PER_GROUP = 4
B_EXTRA = 12000
B_EVERY = 3000
D_CELLS = [(4, 3), (6, 3), (6, 4)]
D_SEEDS = list(range(400, 412))
E_CELLS = [(2, 3), (2, 4), (3, 4)]
E_SEEDS = list(range(600, 610))
R4_CELLS = [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3), (5, 4), (6, 2), (6, 3), (6, 4)]
STAGE_PAIRS = "1000"


def b_seeds(L, k, r4=R4):
    """Arm B sample, fixed by R4 data: the 4 lowest seeds whose latent run used a thought at both R4
    measurement points (ISR_any > 0.7, converged at both), and the 4 lowest that bypassed at both (< 0.3)."""
    users, byp = [], []
    for s in range(400, 420):
        r = json.load(open(os.path.join(r4, "runs", run_name(L, k, "latent", s) + ".json")))
        if not (r["converged"] and r["snapshot"]["converged"]):
            continue
        a, b = r["snapshot"]["isr_max"], max(r["isr"].values())
        if a > 0.7 and b > 0.7:
            users.append(s)
        elif a < 0.3 and b < 0.3:
            byp.append(s)
    return users[:B_PER_GROUP], byp[:B_PER_GROUP]


def jobs(root, r4=R4):
    """(arm, name, argv, est_seconds) for every R5 job."""
    out = []
    est_step = {2: 0.03, 3: 0.05, 4: 0.09, 6: 0.13}
    for L, k in A_CELLS:
        for d in A_SEEDS:
            for i in A_SEEDS:
                out.append(("A", run_name(L, k, "latent", d, tag=f"i{i}"),
                            ["--L", str(L), "--kstar", str(k), "--cond", "latent", "--seed", str(d),
                             "--init_seed", str(i), "--tag", f"i{i}", "--stage_isr_pairs", STAGE_PAIRS], 200))
    for L, k in B_CELLS:
        users, byp = b_seeds(L, k, r4)
        for s in users + byp:
            out.append(("B", run_name(L, k, "latent", s, tag="long"),
                        ["--L", str(L), "--kstar", str(k), "--cond", "latent", "--seed", str(s), "--tag", "long",
                         "--extra_steps", str(B_EXTRA), "--extra_isr_every", str(B_EVERY), "--extra_isr_pairs", "2000",
                         "--stage_isr_pairs", STAGE_PAIRS], B_EXTRA * est_step[L] + 200))
    for L, k in D_CELLS:
        for s in D_SEEDS:
            w = os.path.join(r4, "models", run_name(L, k, "baseline", s) + ".pt")
            out.append(("D", run_name(L, k, "latent", s, tag="warm"),
                        ["--L", str(L), "--kstar", str(k), "--cond", "latent", "--seed", str(s), "--tag", "warm",
                         "--warm_start", w, "--extra_steps", "3000", "--extra_lr_decay",
                         "--stage_isr_pairs", STAGE_PAIRS], 500))
    for L, k in E_CELLS:
        for cond in ("baseline", "latent"):
            for s in E_SEEDS:
                out.append(("E", run_name(L, k, cond, s),
                            ["--L", str(L), "--kstar", str(k), "--cond", cond, "--seed", str(s),
                             "--extra_steps", "3000", "--extra_lr_decay", "--stage_isr_pairs", STAGE_PAIRS], 300))
    for L, k in R4_CELLS:
        out.append(("F", f"F_L{L}_k{k}", ["CROSS", f"{L}:{k}"], 20 * 20))
    return out


def done(root, arm, name):
    if arm == "F":
        L, k = name[3:].split("_k")
        d = os.path.join(root, "F_cross_r4")
        return all(os.path.exists(os.path.join(d, run_name(int(L), int(k), "latent", s) + ".json"))
                   for s in range(400, 420))
    return os.path.exists(os.path.join(root, arm, "runs", name + ".json"))


def run_job(root, arm, name, argv):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log_dir = os.path.join(root, arm, "logs") if arm != "F" else os.path.join(root, "F_cross_r4", "logs")
    os.makedirs(log_dir, exist_ok=True)
    if argv[0] == "CROSS":
        cmd = [sys.executable, os.path.join(HERE, "cross_r4.py"), "--out", os.path.join(root, "F_cross_r4"),
               "--cells", argv[1]]
    else:
        cmd = [sys.executable, os.path.join(HERE, "run_cell.py")] + argv + COMMON + [
            "--out", os.path.join(root, arm, "runs"), "--model_dir", os.path.join(root, arm, "models")]
    t0 = time.time()
    with open(os.path.join(log_dir, name + ".log"), "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    return name, rc, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--root", default=os.path.join(ROOT, "results_r5"))
    p.add_argument("--arms", nargs="+", default=["A", "B", "D", "E", "F"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    todo = sorted([j for j in all_jobs if not done(a.root, j[0], j[1])], key=lambda j: -j[3])
    by_arm = {}
    for arm, *_ in all_jobs:
        by_arm[arm] = by_arm.get(arm, 0) + 1
    print(f"grid_r5: {len(all_jobs)} jobs {by_arm}, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
          f"{a.workers} workers", flush=True)
    if a.dry:
        for arm, name, argv, est in todo:
            print(f"  {arm} {name} ~{est:.0f}s  {' '.join(argv)}")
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
    print(f"grid_r5 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
