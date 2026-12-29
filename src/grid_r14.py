"""Launch round 14 (PREREG_R14.md) on Alpine. One A100 per run; every command is resumable.

  python src/grid_r14.py smoke [--submit]    a few minutes on one GPU, seed 994; stores no measure of use
  python src/grid_r14.py F [--submit]        the 16 forced-first runs, seeds 1400-1415
  python src/grid_r14.py O [--submit]        the open runs, for the seeds whose F run learned the task; refused until
                                             all F runs are finished and at least 8 learned it
  python src/grid_r14.py status              counts only; prints no measure of use
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_r14 import gate, load  # noqa: E402
from r14 import SEEDS  # noqa: E402

SBATCH = ["sbatch", "--parsable", "-M", "alpine", "--export=NONE", "-p", "aa100", "--qos=gpu-normal", "--gres=gpu:a100-40gb:1"]
SCRIPT, LOGS = "slurm/r14_run.sbatch", "results_r14/logs"


def command(what, root):
    if what == "smoke":
        return SBATCH + ["-t", "00:30:00", "-J", "r14-smoke", "-o", f"{LOGS}/%x_%j.log", SCRIPT, "smoke"]
    seeds = SEEDS
    if what == "O":
        g = gate(root)
        assert g["passed"], f"the gate for O is not passed: {g}"
        seeds = g["learned"]
    index = ",".join(str(s - SEEDS[0]) for s in seeds)
    return SBATCH + [f"--array={index}", "-t", "08:00:00", "-J", f"r14-{what}", "-o", f"{LOGS}/%x_i%a_%j.log", SCRIPT, what]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["smoke", "F", "O", "status"])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r14"))
    a = ap.parse_args()
    if a.what == "status":
        print({x: len(v) for x, v in load(a.root).items()}, gate(a.root))
        return
    os.makedirs(os.path.join(a.root, "logs"), exist_ok=True)
    cmd = command(a.what, a.root)
    print(" ".join(cmd))
    if a.submit:
        print(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())


if __name__ == "__main__":
    main()
