"""Post hoc descriptive tables for round 6 (written after the preregistered analysis had been run).

python src/describe_r6.py  ->  results_r6/descriptive_r6.json
No decision rule depends on anything here. It reads the same per-run records as src/analyze_r6.py and adds:
  - the cross-function readout of every thought (the preregistered readout covers only the most-used one);
  - accuracy, swap score and mean-ablation drop ranges by arm;
  - the loaded-model accuracy before any training, with ranges;
  - curriculum steps by arm, including the length of G1's one-hop stage;
  - the seeds whose control (H) status differs from their round-4 status.
"""
import glob
import json
import os
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USE, BYPASS = 0.7, 0.3


def load(root, arm):
    return {os.path.basename(f)[:-5]: json.load(open(f))
            for f in sorted(glob.glob(os.path.join(root, arm, "runs", "*.json")))}


def isr_any(r):
    return max(r["isr"].values())


def rng(v):
    v = [float(x) for x in v]
    return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else None


def describe(root):
    arms = {a: load(root, a) for a in ("G1", "G2", "H")}
    out = {}
    for a, runs in arms.items():
        users = [r for r in runs.values() if r["converged"] and isr_any(r) > USE]
        pattern = Counter()
        shares = []
        for r in users:
            k = r["config"]["kstar"]
            ms = [r["isr_cross"][str(j)]["m_hat"] for j in range(1, k + 1)]
            pattern[f"k{k}: " + ",".join("-" if m is None else str(m) for m in ms)] += 1
            for j in range(1, k + 1):
                c = r["isr_cross"][str(j)]
                if c["m_hat"] is not None:
                    s = c["shares"]
                    shares.append(max(s.values()) if isinstance(s, dict) else max(s))
        per_thought_isr = {}
        for r in users:
            for j, v in r["isr"].items():
                per_thought_isr.setdefault(f"k{r['config']['kstar']}_t{j}", []).append(v)
        out[a] = {
            "n_runs": len(runs),
            "n_users": len(users),
            "n_bypass": sum(r["converged"] and isr_any(r) < BYPASS for r in runs.values()),
            "readout_all_thoughts_users": dict(sorted(pattern.items(), key=lambda x: -x[1])),
            "readout_winning_share": rng(shares),
            "swap_score_by_thought_users_median": {t: float(np.median(v)) for t, v in sorted(per_thought_isr.items())},
            "accuracy": rng([r["acc_at_kstar"] for r in runs.values()]),
            "swap_score": rng([isr_any(r) for r in runs.values()]),
            "max_mean_ablation_drop_users": rng([max(r["ablation_mean_drop"].values()) for r in users]),
            "max_mean_ablation_drop_bypass": rng([max(r["ablation_mean_drop"].values()) for r in runs.values()
                                                  if r["converged"] and isr_any(r) < BYPASS]),
            "curriculum_steps": rng([r["curriculum_log"][-1]["steps"] for r in runs.values()]),
        }
        if a == "G1":
            s1 = []
            for r in runs.values():
                st = [e for e in r["curriculum_log"] if e.get("stage_kmax") == 1]
                if st:
                    s1.append(st[-1]["steps"])
            out[a]["one_hop_stage_end_steps"] = rng(s1)
        ws = [r["warm_start_acc"] for r in runs.values() if "warm_start_acc" in r]
        if ws:
            out[a]["loaded_model_acc"] = {t: rng([w[t] for w in ws]) for t in ("T0", "Tk", "Tk_blocked")}
            out[a]["loaded_model_Tk_below_0.95"] = sum(w["Tk"] < 0.95 for w in ws)
    an = json.load(open(os.path.join(root, "analysis_r6.json")))
    out["control_status_differs_from_round4"] = [
        {k: x[k] for k in ("cell", "seed", "R4", "H", "G2")} for x in an["runs"] if x["H"] != x["R4"]]
    return out


def main():
    root = os.path.join(ROOT, "results_r6")
    res = describe(root)
    with open(os.path.join(root, "descriptive_r6.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
