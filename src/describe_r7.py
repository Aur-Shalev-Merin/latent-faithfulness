"""Post hoc descriptive tables for round 7 (written after the preregistered analysis had been run).

python src/describe_r7.py  ->  results_r7/descriptive_r7.json
No decision rule depends on anything here. It reads the same per-run records as src/analyze_r7.py
(and its output, results_r7/analysis_r7.json) and adds:
  - per-seed agreement of use between arms on the same 36 seeds (JT2 vs R6 G2, JD2 vs R5 D, JS2 vs R4,
    I vs R4, J2 vs J1), which the prereg lists as descriptive ("what the mixed phase changes");
  - accuracy, swap score and mean-ablation ranges by arm;
  - the mixed-phase check, the J1 curriculum (steps, stage caps hit), the J2 loaded-model accuracies,
    with ranges;
  - arm I: the swap score at every 250-step log point, and the largest score any I run reached at a
    log point at which it was converged;
  - the cross-function readout of every thought of every user, per arm;
  - compute (wall-clock seconds summed over runs).
"""
import glob
import json
import os
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USE, BYPASS, CONVERGE = 0.7, 0.3, 0.95


def load(root, arm):
    return {os.path.basename(f)[:-5]: json.load(open(f))
            for f in sorted(glob.glob(os.path.join(root, arm, "runs", "*.json")))}


def isr_any(r):
    return max(r["isr"].values())


def rng(v):
    v = [float(x) for x in v if x is not None]
    return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else None


def agree(rows, a, b):
    c = Counter(f"{x[a]}|{x[b]}" for x in rows)
    return {"pairs (first|second)": dict(sorted(c.items())),
            "same_status": sum(x[a] == x[b] for x in rows), "n": len(rows)}


def readout_pattern(users):
    pat = Counter()
    for r in users:
        k = r["config"]["kstar"]
        ms = [r["isr_cross"][str(j)]["m_hat"] for j in range(1, k + 1)]
        pat[f"k{k}: " + ",".join("-" if m is None else str(m) for m in ms)] += 1
    return dict(sorted(pat.items(), key=lambda x: -x[1]))


def describe(root):
    arms = {a: load(root, a) for a in ("I", "IB", "JT1", "JT2", "JD1", "JD2", "JS1", "JS2")}
    an = json.load(open(os.path.join(root, "analysis_r7.json")))
    rows = an["runs"]
    out = {"agreement_same_seeds": {
        "JT2_vs_G2 (thought first, with vs without mixed phase)": agree(rows, "JT2", "G2"),
        "JD2_vs_D (direct first, with vs without mixed phase)": agree(rows, "JD2", "D"),
        "JS2_vs_R4 (scratch, with vs without mixed phase)": agree(rows, "JS2", "R4"),
        "I_vs_R4 (without vs with curriculum)": agree(rows, "I", "R4"),
        "JS2_vs_JT2": agree(rows, "JS2", "JT2"),
    }}
    out["seeds"] = {
        "JT2_not_use": [{k: x[k] for k in ("cell", "seed", "JT1", "JT2", "G2", "R4")} for x in rows if x["JT2"] != "use"],
        "JD2_use": [{k: x[k] for k in ("cell", "seed", "JD1", "JD2", "D", "R4")} for x in rows if x["JD2"] == "use"],
        "D_use": [{k: x[k] for k in ("cell", "seed", "JD2", "D", "R4")} for x in rows if x["D"] == "use"],
    }
    by_arm = {}
    for a, runs in arms.items():
        v = list(runs.values())
        e = {"n": len(v), "accuracy": rng([r["acc_at_kstar"] for r in v]),
             "curriculum_steps": rng([r["curriculum_log"][-1]["steps"] for r in v]),
             "final_stage_mastered": sum(r["curriculum_log"][-1]["mastered"] for r in v)}
        if a != "IB":
            users = [r for r in v if r["converged"] and isr_any(r) > USE]
            byp = [r for r in v if r["converged"] and isr_any(r) < BYPASS]
            e.update({"swap_score": rng([isr_any(r) for r in v]),
                      "n_use": len(users), "n_bypass": len(byp),
                      "max_mean_ablation_drop_users": rng([max(r["ablation_mean_drop"].values()) for r in users]),
                      "max_mean_ablation_drop_bypass": rng([max(r["ablation_mean_drop"].values()) for r in byp]),
                      "readout_all_thoughts_users": readout_pattern(users)})
        if a.endswith("1") and a.startswith("J"):
            e["mix_check_erase"] = rng([r["mix_check"]["erase"] for r in v])
            e["mix_check_block"] = rng([r["mix_check"]["block"] for r in v])
            e["acc_both_open_below_0.95"] = sum(r["acc_at_kstar"] < CONVERGE for r in v)
            e["hit_stage_cap"] = sum(any(not s["mastered"] for s in r["curriculum_log"]) for r in v)
        ws = [r["warm_start_acc"] for r in v if "warm_start_acc" in r]
        if ws:
            e["loaded_model_acc"] = {t: rng([w[t] for w in ws]) for t in ("T0", "Tk", "Tk_blocked", "Tk_erased")
                                     if all(t in w for w in ws)}
            e["loaded_model_Tk_below_0.95"] = sum(w["Tk"] < CONVERGE for w in ws)
        by_arm[a] = e
    out["by_arm"] = by_arm

    # arm I: swap score over the main phase
    steps = sorted({e["step"] for r in arms["I"].values() for e in r.get("main_isr_log", [])})
    traj = {}
    for s in steps:
        es = [e for r in arms["I"].values() for e in r["main_isr_log"] if e["step"] == s]
        traj[str(s)] = {"n_runs_logged": len(es), "acc": rng([e["acc"] for e in es]),
                        "swap_score": rng([max(e["isr"].values()) for e in es]),
                        "n_converged": sum(e["acc"] >= CONVERGE for e in es),
                        "n_use_while_converged": sum(e["acc"] >= CONVERGE and max(e["isr"].values()) > USE for e in es)}
    out["I_main_phase_log"] = traj
    conv_scores = [max(e["isr"].values()) for r in arms["I"].values() for e in r["main_isr_log"] if e["acc"] >= CONVERGE]
    out["I_largest_swap_score_at_converged_log_point"] = max(conv_scores) if conv_scores else None
    out["I_largest_swap_score_at_any_log_point"] = max(max(e["isr"].values()) for r in arms["I"].values()
                                                       for e in r["main_isr_log"])
    secs = {a: sum(r.get("wallclock_s", 0.0) for r in runs.values()) for a, runs in arms.items()}
    out["compute_cpu_hours"] = {"by_arm": {a: round(s / 3600, 2) for a, s in secs.items()},
                                "total": round(sum(secs.values()) / 3600, 2)}
    return out


def main():
    root = os.path.join(ROOT, "results_r7")
    res = describe(root)
    with open(os.path.join(root, "descriptive_r7.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
