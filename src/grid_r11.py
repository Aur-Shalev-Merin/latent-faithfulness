"""Launch round 11 (PREREG_R11.md) on CU's Alpine cluster: one Slurm array job per arm, one task per
seed (1100-1109), one A100 per task. Resumable: a run whose record exists does nothing, and a run with a
checkpoint resumes from its last finished epoch with the identical command.

Wave 1: PB, SB, PC. Wave 2: PD (needs PB's final models), PN, SC, SN; submitted only when every wave 1
run has finished and the S11 gate (PC accuracy only, analyze_r11.s11) allows it.

Usage (from the repository root, on an Alpine login node):
  python src/grid_r11.py --wave 1 [--submit]
  python src/grid_r11.py --wave 2 [--submit]
  python src/grid_r11.py --status
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_r11 import WAVE1, WAVE2, load, s11  # noqa: E402
from r11_coconut import ARMS, SEEDS  # noqa: E402

SBATCH = ["sbatch", "--parsable", "-M", "alpine", "--export=NONE", "-p", "aa100", "--qos=gpu-normal",
          "--gres=gpu:a100-40gb:1", "-t", "06:00:00"]


def jobs(wave):
    return [(arm, s) for arm in (WAVE1 if wave == 1 else WAVE2) for s in SEEDS]


def command(arm, results="results_r11"):
    return SBATCH + [f"--array=0-{len(SEEDS) - 1}", "-J", f"r11-{arm}",
                     "-o", f"{results}/logs/%x_i%a_%j.log", "slurm/r11_run.sbatch", arm]


def wave2_ready(root):
    recs = load(root)
    missing = [(a, s) for a, s in jobs(1) if s not in recs[a]]
    gate = s11(recs)
    return missing, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, choices=[1, 2])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r11"))
    a = ap.parse_args()
    if a.status:
        recs = load(a.root)
        for arm in ARMS:
            print(arm, f"{len(recs[arm])}/{len(SEEDS)} finished")
        return
    assert a.wave, "--wave 1 or --wave 2"
    if a.wave == 2:
        missing, gate = wave2_ready(a.root)
        assert not missing, f"wave 1 not finished: {missing}"
        print(f"S11 gate: {gate['outcome']} ({gate['n_acc_ge_0.90']}/10 PC runs at accuracy >= 0.90)")
        assert gate["wave2_allowed"], "S11: not replicated; the round stops after wave 1 (prereg)"
    os.makedirs(os.path.join(a.root, "logs"), exist_ok=True)
    for arm in (WAVE1 if a.wave == 1 else WAVE2):
        cmd = command(arm)
        print(" ".join(cmd))
        if a.submit:
            print(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())


if __name__ == "__main__":
    main()
