"""Launch the Phase 1 grid. Resumable (skips cells whose JSON exists), parallel
(one single-threaded process per CPU core), baselines first.

Usage: python src/grid.py [--workers 4] [--dry]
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

LAYERS = [1, 2, 3, 4, 6]
KSTARS = [1, 2, 3, 4, 5, 6]
SEEDS = [0, 1, 2]


def cells():
    out = []
    for cond in ["baseline", "latent"]:              # baselines first: D*(L) known early
        for L in sorted(LAYERS, reverse=True):        # expensive cells first, for packing
            for k in sorted(KSTARS, reverse=True):
                for s in SEEDS:
                    out.append((L, k, cond, s))
    return out


def run_one(cell, out_dir, log_dir):
    L, k, cond, s = cell
    name = run_name(L, k, cond, s)
    cmd = [sys.executable, os.path.join(HERE, "run_cell.py"), "--L", str(L), "--kstar", str(k),
           "--cond", cond, "--seed", str(s), "--out", out_dir,
           "--model_dir", os.path.join(ROOT, "results", "models"), "--threads", "1"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(log_dir, name + ".log"), "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    return name, rc, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(ROOT, "results", "runs"))
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    log_dir = os.path.join(ROOT, "results", "logs")
    os.makedirs(a.out, exist_ok=True); os.makedirs(log_dir, exist_ok=True)
    todo = [c for c in cells() if not os.path.exists(os.path.join(a.out, run_name(*c) + ".json"))]
    total = len(cells())
    print(f"grid: {total} cells, {total - len(todo)} done, {len(todo)} to run, {a.workers} workers", flush=True)
    if a.dry:
        for c in todo:
            print("  ", run_name(*c))
        return
    done = total - len(todo)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_one, c, a.out, log_dir): c for c in todo}
        for fut in as_completed(futs):
            name, rc, dt = fut.result()
            done += 1
            path = os.path.join(a.out, name + ".json")
            if rc != 0 or not os.path.exists(path):
                print(f"[{done}/{total}] {name}: FAILED rc={rc} ({dt:.0f}s), see results/logs/{name}.log", flush=True)
                continue
            r = json.load(open(path))
            line = (f"[{done}/{total}] {name}: acc={r['acc_at_kstar']:.3f} (chance {r['chance_at_kstar']:.3f}) "
                    f"conv={r['converged']} steps={r['steps']}")
            if r["config"]["cond"] == "latent":
                line += f" ISR_first={r['isr_first']:.3f} ISR_mean={r['isr_mean']:.3f}"
            print(line + f" ({dt:.0f}s, elapsed {(time.time() - t0) / 60:.1f}m)", flush=True)
    print("grid: finished", flush=True)


if __name__ == "__main__":
    main()
