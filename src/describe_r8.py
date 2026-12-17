"""Post hoc descriptive tables for round 8 (written after the preregistered analysis had been run).

python src/describe_r8.py  ->  results_r8/descriptive_r8.json
No decision rule depends on anything here. It reads the same per-run records as src/analyze_r8.py
(and its output, results_r8/analysis_r8.json) and adds:
  - KB (no thought, no curriculum) by cell: accuracy range, how far each cell's mean is from the class
    boundaries, convergence, steps to criterion, runs that hit the 20,000-step cap, and the per-seed
    change against R5 arm E's no-thought models (same seeds 600-609, trained with the curriculum);
  - how H8a's evaluable set depends on the class of each cell (counts per cell);
  - accuracy, swap score and mean-ablation ranges for K and M, by status;
  - the K runs that are not users and the M runs that are, with their swap scores and the status of the
    same seed in R5 arm E or R4;
  - the cross-function readout of every thought of every user (K, M, and R5 arm E's users for
    comparison);
  - the 250-step main-phase log of K and M (accuracy, swap score, users among converged runs);
  - compute (wall-clock seconds summed over runs).
"""
import glob
import json
import os
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USE, BYPASS, CONVERGE = 0.7, 0.3, 0.95
SOLVED, UNSOLVED = 0.999, 0.99


def load(path):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(path, "*.json")))}


def isr_any(r):
    return max(r["isr"].values())


def status(r):
    if r is None:
        return "missing"
    if not r["converged"]:
        return "not_converged"
    s = isr_any(r)
    return "use" if s > USE else "bypass" if s < BYPASS else "middle"


def rng(v):
    v = [float(x) for x in v if x is not None]
    return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else None


def readout_pattern(users):
    pat = Counter()
    for r in users:
        k = r["config"]["kstar"]
        ms = [r["isr_cross"][str(j)]["m_hat"] for j in range(1, k + 1)]
        pat[f"k{k}: " + ",".join("-" if m is None else str(m) for m in ms)] += 1
    return dict(sorted(pat.items(), key=lambda x: -x[1]))


def cell_of(name):
    p = name.split("_")
    return f"{p[0]}{p[1]}"


def seed_of(name):
    return int([x for x in name.split("_") if x.startswith("s") and x[1:].isdigit()][0][1:])


def main_log(runs):
    steps = sorted({e["step"] for r in runs for e in r.get("main_isr_log", [])})
    out = {}
    for s in steps:
        es = [e for r in runs for e in r["main_isr_log"] if e["step"] == s]
        out[str(s)] = {"n_runs_logged": len(es), "acc": rng([e["acc"] for e in es]),
                       "swap_score": rng([max(e["isr"].values()) for e in es]),
                       "n_converged": sum(e["acc"] >= CONVERGE for e in es),
                       "n_use_while_converged": sum(e["acc"] >= CONVERGE and max(e["isr"].values()) > USE for e in es)}
    return out


def by_status(runs):
    out = {}
    for lab in ("use", "middle", "bypass", "not_converged"):
        v = [r for r in runs if status(r) == lab]
        if v:
            out[lab] = {"n": len(v), "accuracy": rng([r["acc_at_kstar"] for r in v]),
                        "swap_score": rng([isr_any(r) for r in v]),
                        "max_mean_ablation_drop": rng([max(r["ablation_mean_drop"].values()) for r in v])}
    return out


def describe(root, r5dir):
    K, KB, M = (load(os.path.join(root, a, "runs")) for a in ("K", "KB", "M"))
    E = load(os.path.join(r5dir, "E", "runs"))
    an = json.load(open(os.path.join(root, "analysis_r8.json")))
    out = {}

    # ---- KB: need without the curriculum
    kb = {}
    for c in sorted({cell_of(n) for n in KB}):
        runs = {n: r for n, r in KB.items() if cell_of(n) == c}
        accs = [r["acc_at_kstar"] for r in runs.values()]
        b = float(np.mean(accs))
        pairs = []
        for n, r in runs.items():
            en = n.replace("_nocur", "")
            if en in E:
                pairs.append(r["acc_at_kstar"] - E[en]["acc_at_kstar"])
        kb[c] = {"accuracy": rng(accs), "mean_b": b,
                 "distance_to_0.99_boundary": b - UNSOLVED, "distance_to_0.999_boundary": b - SOLVED,
                 "converged": f"{sum(r['converged'] for r in runs.values())}/{len(runs)}",
                 "steps_to_criterion": rng([r["curriculum_log"][-1]["steps"] for r in runs.values()]),
                 "hit_20000_cap": sum(not r["curriculum_log"][-1]["mastered"] for r in runs.values()),
                 "R5_E_no_thought_same_seeds": rng([E[n.replace('_nocur', '')]["acc_at_kstar"]
                                                   for n in runs if n.replace("_nocur", "") in E]),
                 "change_without_minus_with_curriculum_same_seeds": rng(pairs)}
    out["KB_by_cell"] = kb

    # ---- H8a's evaluable set, cell by cell
    rows = an["runs_K"]
    out["H8a_evaluable_by_cell"] = {
        c: {"class": an["need_without_curriculum"][c]["class"],
            "converged_K": sum(x["K"] in ("use", "middle", "bypass") for x in rows if x["cell"] == c),
            "K_use": sum(x["K"] == "use" for x in rows if x["cell"] == c)}
        for c in an["need_without_curriculum"]}

    # ---- K and M by status
    out["K_by_status"] = by_status(list(K.values()))
    out["M_by_status"] = by_status(list(M.values()))
    out["K_not_use"] = [{"run": n, "swap_score": isr_any(r), "acc": r["acc_at_kstar"],
                         "KB_acc": KB.get(n.replace("_latent_", "_baseline_"), {}).get("acc_at_kstar"),
                         "R5_E": status(E.get(n.replace("_nocur", ""))) if n.replace("_nocur", "") in E else "not_in_E",
                         "R5_E_swap_score": isr_any(E[n.replace("_nocur", "")]) if n.replace("_nocur", "") in E else None}
                        for n, r in K.items() if status(r) != "use"]
    mrows = {(x["cell"], x["seed"]): x for x in an["runs_M"]}
    out["M_use"] = [{"run": n, "swap_score": isr_any(r), "R4": mrows[(cell_of(n), seed_of(n))]["R4"],
                     "I": mrows[(cell_of(n), seed_of(n))]["I"]}
                    for n, r in M.items() if status(r) == "use"]
    out["M_not_bypass_not_use"] = [{"run": n, "status": status(r), "swap_score": isr_any(r)}
                                   for n, r in M.items() if status(r) not in ("use", "bypass")]
    out["M_swap_score_bins"] = dict(Counter("<0.1" if isr_any(r) < 0.1 else "0.1-0.3" if isr_any(r) < BYPASS
                                            else "0.3-0.7" if isr_any(r) <= USE else ">0.7" for r in M.values()))
    out["readout_all_thoughts_users"] = {
        "K": readout_pattern([r for r in K.values() if status(r) == "use"]),
        "M": readout_pattern([r for r in M.values() if status(r) == "use"]),
        "R5_E_with_curriculum (same K cells, seeds 600-609)": readout_pattern(
            [r for n, r in E.items() if "_latent_" in n and status(r) == "use"])}

    # ---- the 250-step main-phase log
    out["K_main_phase_log"] = main_log(list(K.values()))
    out["M_main_phase_log"] = main_log(list(M.values()))
    conv = [max(e["isr"].values()) for r in M.values() if status(r) == "bypass"
            for e in r["main_isr_log"] if e["acc"] >= CONVERGE]
    out["M_bypassers_largest_swap_score_at_converged_log_point"] = max(conv) if conv else None

    secs = {a: sum(r.get("wallclock_s", 0.0) for r in runs.values()) for a, runs in (("K", K), ("KB", KB), ("M", M))}
    out["compute_cpu_hours"] = {"by_arm": {a: round(s / 3600, 2) for a, s in secs.items()},
                                "total": round(sum(secs.values()) / 3600, 2)}
    return out


def main():
    root = os.path.join(ROOT, "results_r8")
    res = describe(root, os.path.join(ROOT, "results_r5"))
    with open(os.path.join(root, "descriptive_r8.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
