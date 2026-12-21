"""Launch round 11 (PREREG_R11.md) on CU's Alpine cluster. Every run is one Slurm task on one A100.
Resumable: a run whose record exists does nothing, and a run with a checkpoint resumes from its last
finished epoch with the identical command.

  dry     off-grid dry runs: PC and PB on seed 992, SC on seeds 993 and 994 (results_r11/dry). They
          keep accuracy, the identity check and timing only.
  wave 1  PB and PC (and SB if the random-start arms run). Allowed when the dry gate passes: PC's dry
          run converged with the identity check passing. The random-start arms run only if at least
          one SC dry run converged.
  wave 2  PW (needs PB's final models) and PN (and SC, SN). Allowed when every wave 1 run has
          finished and the S11 gate (PC accuracy after 50 epochs only) allows it.

Usage (from the repository root, on an Alpine login node):
  python src/grid_r11.py --wave dry|1|2 [--submit]
  python src/grid_r11.py --status
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_r11 import DRY, WAVE1, WAVE2, dry_gate, load, s11  # noqa: E402
from r11_coconut import ARMS, SEEDS  # noqa: E402

SBATCH = ["sbatch", "--parsable", "-M", "alpine", "--export=NONE", "-p", "aa100", "--qos=gpu-normal",
          "--gres=gpu:a100-40gb:1", "-t", "08:00:00"]


def arms(wave, s_arms):
    w = WAVE1 if wave == 1 else WAVE2
    return w["P"] + (w["S"] if s_arms else [])


def jobs(wave, s_arms=True):
    return [(arm, s) for arm in arms(wave, s_arms) for s in SEEDS]


def command(arm, seed=None, results="results_r11"):
    if seed is not None:  # a single dry run
        return SBATCH + ["-J", f"r11dry-{arm}-{seed}", "-o", f"{results}/logs/%x_%j.log",
                         "slurm/r11_run.sbatch", arm, str(seed), "--dry"]
    return SBATCH + [f"--array=0-{len(SEEDS) - 1}", "-J", f"r11-{arm}",
                     "-o", f"{results}/logs/%x_i%a_%j.log", "slurm/r11_run.sbatch", arm]


def commands(wave, root):
    if wave == "dry":
        return [command(arm, s) for arm, seeds in DRY.items() for s in seeds]
    gate = dry_gate(root)
    print(f"dry gate: {gate}")
    assert gate["grid_allowed"], "dry gate not passed: the code is fixed and the prereg amended first"
    if wave == "2":
        recs = load(root)
        missing = [(a, s) for a, s in jobs(1, gate["s_arms"]) if s not in recs[a]]
        assert not missing, f"wave 1 not finished: {missing}"
        g = s11(recs)
        print(f"S11 gate: {g['outcome']} ({g['n_acc_ge_0.90']}/10 PC runs at accuracy >= 0.90 after 50 epochs)")
        assert g["wave2_allowed"], "S11: not replicated; the round stops after wave 1 (prereg)"
    return [command(arm) for arm in arms(int(wave), gate["s_arms"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["dry", "1", "2"])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r11"))
    a = ap.parse_args()
    if a.status:
        recs = load(a.root)
        for arm in ARMS:
            print(arm, f"{len(recs[arm])}/{len(SEEDS)} finished")
        print("dry gate:", dry_gate(a.root))
        return
    assert a.wave, "--wave dry, 1 or 2"
    os.makedirs(os.path.join(a.root, "logs"), exist_ok=True)
    for cmd in commands(a.wave, a.root):
        print(" ".join(cmd))
        if a.submit:
            print(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())


if __name__ == "__main__":
    main()
