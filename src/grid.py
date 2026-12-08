"""Launch a grid of runs (Phase 1, R1, R2, R3, R4). Resumable (skips cells whose JSON exists), parallel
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


def cells(layers=LAYERS, kstars=KSTARS, seeds=SEEDS, only=None):
    """All (L, k*, cond, seed); with `only` (a set of (L, k*) pairs), just those cells."""
    out = []
    for cond in ["baseline", "latent"]:              # baselines first: D*(L) known early
        for L in sorted(layers, reverse=True):        # expensive cells first, for packing
            for k in sorted(kstars, reverse=True):
                if only is not None and (L, k) not in only:
                    continue
                for s in seeds:
                    out.append((L, k, cond, s))
    return out


def run_one(cell, out_dir, log_dir, model_dir, cell_seeded=False, extra_steps=0, extra_lr_decay=False):
    L, k, cond, s = cell
    name = run_name(L, k, cond, s)
    cmd = [sys.executable, os.path.join(HERE, "run_cell.py"), "--L", str(L), "--kstar", str(k),
           "--cond", cond, "--seed", str(s), "--out", out_dir,
           "--model_dir", model_dir, "--threads", "1"] + (["--cell_seeded"] if cell_seeded else []) \
        + (["--extra_steps", str(extra_steps)] if extra_steps else []) \
        + (["--extra_lr_decay"] if extra_lr_decay else [])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(log_dir, name + ".log"), "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    return name, rc, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--root", default=os.path.join(ROOT, "results"),
                   help="results root: runs/, logs/, models/ go under it")
    p.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    p.add_argument("--kstars", type=int, nargs="+", default=KSTARS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--cells", nargs="+", default=None, metavar="L:K",
                   help="run only these (L, k*) cells, e.g. 2:1 4:3 (must lie within --layers x --kstars)")
    p.add_argument("--cell_seeded", action="store_true")
    p.add_argument("--extra_steps", type=int, default=0, help="R4: fixed extra training after the curriculum")
    p.add_argument("--extra_lr_decay", action="store_true", help="R4: decay the learning rate to 0 over the extra steps")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    a.out = os.path.join(a.root, "runs")
    log_dir = os.path.join(a.root, "logs")
    model_dir = os.path.join(a.root, "models")
    only = None if a.cells is None else {tuple(int(x) for x in c.split(":")) for c in a.cells}
    grid = cells(a.layers, a.kstars, a.seeds, only)
    if only is not None and len({(L, k) for L, k, _, _ in grid}) != len(only):
        sys.exit("grid: some --cells are outside --layers x --kstars")
    os.makedirs(a.out, exist_ok=True); os.makedirs(log_dir, exist_ok=True)
    todo = [c for c in grid if not os.path.exists(os.path.join(a.out, run_name(*c) + ".json"))]
    total = len(grid)
    print(f"grid: {total} cells, {total - len(todo)} done, {len(todo)} to run, {a.workers} workers", flush=True)
    if a.dry:
        for c in todo:
            print("  ", run_name(*c))
        return
    done = total - len(todo)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_one, c, a.out, log_dir, model_dir, a.cell_seeded, a.extra_steps, a.extra_lr_decay): c for c in todo}
        for fut in as_completed(futs):
            name, rc, dt = fut.result()
            done += 1
            path = os.path.join(a.out, name + ".json")
            if rc != 0 or not os.path.exists(path):
                print(f"[{done}/{total}] {name}: FAILED rc={rc} ({dt:.0f}s), see {log_dir}/{name}.log", flush=True)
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
