"""Launch round 12 (PREREG_R12.md) on Alpine. One A100 per run; every command is resumable.

  python src/grid_r12.py pilot A [--submit]   F, O and D on seed 995 (keeps no use measure)
  python src/grid_r12.py pilot B [--submit]   seed 996; refused unless level A's pilots finished and failed
  python src/grid_r12.py grid [--submit]      seeds 1200-1209 at the level whose pilots passed; D only if its
                                              pilot converged
  python src/grid_r12.py status
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_r12 import choose_level, load, pilot_gate  # noqa: E402
from r12 import ARMS, PILOT_SEED, SEEDS  # noqa: E402

SBATCH = ["sbatch", "--parsable", "-M", "alpine", "--export=NONE", "-p", "aa100", "--qos=gpu-normal",
          "--gres=gpu:a100-40gb:1", "-t", "08:00:00"]
SCRIPT, LOGS = "slurm/r12_run.sbatch", "results_r12/logs"


def commands(what, level, root):
    if what == "pilot":
        if level == "B":
            a = pilot_gate(root, "A")
            assert a["complete"] and a["identity_ok"] and not a["passed"], "level B is only for a finished, failed level A"
        return [SBATCH + ["-J", f"r12pilot-{level}-{x}", "-o", f"{LOGS}/%x_%j.log", SCRIPT, x, level,
                          str(PILOT_SEED[level])] for x in ARMS]
    level, gates = choose_level(root)
    print("pilot gates:", gates)
    assert level, "no level has passed its pilots (prereg, Section 6)"
    arms = [x for x in ARMS if x != "D" or gates[level]["run_D"]]
    return [SBATCH + [f"--array=0-{len(SEEDS) - 1}", "-J", f"r12-{x}", "-o", f"{LOGS}/%x_i%a_%j.log", SCRIPT, x, level]
            for x in arms]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pilot", "grid", "status"])
    ap.add_argument("level", nargs="?", choices=["A", "B"])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r12"))
    a = ap.parse_args()
    if a.what == "status":
        print({x: f"{len(v)}/{len(SEEDS)}" for x, v in load(a.root).items()})
        print("level and gates:", choose_level(a.root))
        return
    assert (a.what == "pilot") == (a.level is not None), "give a level for pilots only"
    os.makedirs(os.path.join(a.root, "logs"), exist_ok=True)
    for cmd in commands(a.what, a.level, a.root):
        print(" ".join(cmd))
        if a.submit:
            print(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())


if __name__ == "__main__":
    main()
