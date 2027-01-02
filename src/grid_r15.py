"""Launch round 15 (PREREG_R15.md) on Alpine. One A100 per run; every command is resumable.

  python src/grid_r15.py check               are round 14's 12 saved models there? (looks at file sizes only)
  python src/grid_r15.py smoke [--submit]    a few minutes on one GPU, seed 994; stores no measure of use
  python src/grid_r15.py run [--submit]      the 12 runs; refused unless all 12 models are there and the smoke run finished
  python src/grid_r15.py status              counts and sanity checks only; prints no measure of use
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_r15 import load, sanity  # noqa: E402
from r14 import SEEDS as SEEDS14, SMOKE_SEED  # noqa: E402
from r15 import SEEDS, model14_path, record_path  # noqa: E402

SBATCH = ["sbatch", "--parsable", "-M", "alpine", "--export=NONE", "-p", "aa100", "--qos=gpu-normal", "--gres=gpu:a100-40gb:1"]
SCRIPT, LOGS = "slurm/r15_run.sbatch", "results_r15/logs"
MIN_BYTES = 400 * 10 ** 6                           # GPT-2 small in fp32 is about 500 MB


def missing(models14, min_bytes=MIN_BYTES):
    """Seeds whose saved round 14 model is absent or too small to be whole."""
    paths = {s: model14_path(models14, s) for s in SEEDS}
    return [s for s, p in paths.items() if not os.path.exists(p) or os.path.getsize(p) < min_bytes]


def command(what, root, models14, min_bytes=MIN_BYTES):
    if what == "smoke":
        return SBATCH + ["-t", "00:30:00", "-J", "r15-smoke", "-o", f"{LOGS}/%x_%j.log", SCRIPT, "smoke"]
    gone = missing(models14, min_bytes)
    assert not gone, f"round 14 models missing for seeds {gone}; nothing is run (prereg, Section 3)"
    assert os.path.exists(record_path(os.path.join(root, "smoke"), SMOKE_SEED)), "the smoke run has not finished"
    index = ",".join(str(s - SEEDS14[0]) for s in SEEDS)
    return SBATCH + [f"--array={index}", "-t", "06:00:00", "-J", "r15-run", "-o", f"{LOGS}/%x_i%a_%j.log", SCRIPT, "run"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "smoke", "run", "status"])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r15"))
    ap.add_argument("--models14", default=f"/projects/{os.environ.get('USER', '')}/r14/models")
    a = ap.parse_args()
    if a.what == "check":
        gone = missing(a.models14)
        print(f"{len(SEEDS) - len(gone)} of {len(SEEDS)} round 14 models found" + (f"; missing: {gone}" if gone else ""))
        return
    if a.what == "status":
        print(sanity(load(a.root)))
        return
    os.makedirs(os.path.join(a.root, "logs"), exist_ok=True)
    cmd = command(a.what, a.root, a.models14)
    print(" ".join(cmd))
    if a.submit:
        print(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())


if __name__ == "__main__":
    main()
