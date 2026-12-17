"""Launch round 7 (PREREG_R7.md). One pool of single-threaded workers; resumable (a run whose JSON exists
is skipped); longest jobs start first.

  I   no curriculum. From scratch, a single stage from step 0 (NOCUR below), then 3,000 extra steps with
      the learning rate decayed to 0. Thought model (I) and no-thought model (IB), same init and data
      streams as the R4 runs of the same cell and seed; the thought model also logs accuracy and ISR at k*
      every 250 steps of the main phase.
  J   a race between two routes that both work. Per start point, two runs in sequence:
      J1 "mixed":    R4 latent protocol with mixed routes: odd steps erase every fed-back thought (only the
                     direct route works), even steps switch the start-node block on (only the thought
                     route works). The curriculum advances only when both are >= 0.95.
      J2 "released": R4 latent protocol from the J1 model, nothing forced.
      Start points of J1:
        JT  thought route first: the R6 forced model (results_r6/G1) of the same cell and seed;
        JD  direct route first:  the R4 no-thought model (results_r4) of the same cell and seed;
        JS  neither:             random initialisation (that of the R4 thought model of the same seed).

Cells and seeds are those of R5 arm D and R6: L4 k*=3, L6 k*=3, L6 k*=4, seeds 400-411.

Usage: python src/grid_r7.py [--workers 4] [--arms I IB JT JD JS] [--dry]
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
R6 = os.path.join(ROOT, "results_r6")
CELLS = [(4, 3), (6, 3), (6, 4)]
SEEDS = list(range(400, 412))
NOCUR = "fixed"                      # arm I: every batch at k* from step 0
COMMON = ["--cell_seeded", "--threads", "1", "--extra_steps", "3000", "--extra_lr_decay"]
LATENT = ["--cond", "latent"] + COMMON + ["--cross_pairs", "2000", "--stage_isr_pairs", "1000"]
STARTS = ("T", "D", "S")
# seconds per job (J: J1 + J2), from the dry runs; used only to start the longest jobs first
EST = {"I": {(4, 3): 500, (6, 3): 700, (6, 4): 930}, "IB": {(4, 3): 290, (6, 3): 400, (6, 4): 500},
       "J": {(4, 3): 1050, (6, 3): 1500, (6, 4): 2300}}


def i_name(L, k, s, cond="latent"):
    return run_name(L, k, cond, s, tag="nocur")


def j1_name(L, k, s, start):
    return run_name(L, k, "latent", s, tag=f"mixed{start}")


def j2_name(L, k, s, start):
    return run_name(L, k, "latent", s, tag=f"released{start}")


def _out(root, arm):
    return ["--out", os.path.join(root, arm, "runs"), "--model_dir", os.path.join(root, arm, "models")]


def _cell(L, k, s, tag):
    return ["--L", str(L), "--kstar", str(k), "--seed", str(s), "--tag", tag]


def i_argv(root, L, k, s):
    return _cell(L, k, s, "nocur") + LATENT + ["--no_curriculum", NOCUR, "--isr_every", "250",
                                                "--isr_every_pairs", "500"] + _out(root, "I")


def ib_argv(root, L, k, s):
    return _cell(L, k, s, "nocur") + ["--cond", "baseline"] + COMMON + ["--no_curriculum", NOCUR] + _out(root, "IB")


def start_model(start, L, k, s, r4=R4, r6=R6):
    if start == "T":
        return os.path.join(r6, "G1", "models", run_name(L, k, "latent", s, tag="forced") + ".pt")
    if start == "D":
        return os.path.join(r4, "models", run_name(L, k, "baseline", s) + ".pt")
    return ""


def j1_argv(root, L, k, s, start, r4=R4, r6=R6):
    w = start_model(start, L, k, s, r4, r6)
    return (_cell(L, k, s, f"mixed{start}") + LATENT + ["--mix_routes"] + (["--warm_start", w] if w else [])
            + _out(root, f"J{start}1"))


def j2_argv(root, L, k, s, start):
    w = os.path.join(root, f"J{start}1", "models", j1_name(L, k, s, start) + ".pt")
    return (_cell(L, k, s, f"released{start}") + LATENT + ["--warm_start", w, "--release_check", "--erase_check"]
            + _out(root, f"J{start}2"))


def jobs(root, r4=R4, r6=R6):
    """(arm, name, [(sub_arm, run_name, argv), ...] run in order, est_seconds)."""
    out = []
    for L, k in CELLS:
        for s in SEEDS:
            out.append(("I", i_name(L, k, s), [("I", i_name(L, k, s), i_argv(root, L, k, s))], EST["I"][(L, k)]))
            out.append(("IB", i_name(L, k, s, "baseline"),
                        [("IB", i_name(L, k, s, "baseline"), ib_argv(root, L, k, s))], EST["IB"][(L, k)]))
            for st in STARTS:
                out.append((f"J{st}", j2_name(L, k, s, st),
                            [(f"J{st}1", j1_name(L, k, s, st), j1_argv(root, L, k, s, st, r4, r6)),
                             (f"J{st}2", j2_name(L, k, s, st), j2_argv(root, L, k, s, st))], EST["J"][(L, k)]))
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
    p.add_argument("--root", default=os.path.join(ROOT, "results_r7"))
    p.add_argument("--arms", nargs="+", default=["I", "IB", "JT", "JD", "JS"])
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    all_jobs = [j for j in jobs(a.root) if j[0] in a.arms]
    todo = sorted([j for j in all_jobs if not run_exists(a.root, j[2][-1][0], j[2][-1][1])], key=lambda j: -j[3])
    print(f"grid_r7: {len(all_jobs)} jobs, {len(all_jobs) - len(todo)} done, {len(todo)} to run, "
          f"{a.workers} workers", flush=True)
    if a.dry:
        for arm, name, steps, est in todo:
            print(f"  {arm} {name} ~{est:.0f}s")
            for sub, n, argv in steps:
                print(f"      {sub} {n}: {' '.join(argv)}")
        return
    missing = sorted({argv[argv.index("--warm_start") + 1] for _, _, steps, _ in todo for sub, _, argv in steps
                      if "--warm_start" in argv and sub.endswith("1") and not os.path.exists(argv[argv.index("--warm_start") + 1])})
    if missing:
        sys.exit(f"grid_r7: {len(missing)} start models missing, e.g. {missing[0]}")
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
    print(f"grid_r7 finished: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
