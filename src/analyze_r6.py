"""Round 6 analysis (PREREG_R6.md). Every decision rule is a pure function, tested on synthetic data in
tests/test_analyze_r6.py before any R6 run exists.

Usage: python src/analyze_r6.py [--root results_r6] [--r4 results_r4] [--r5 results_r5]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from analyze_r5 import (USE, BYPASS, status, isr_any, wilson, mcnemar_one_sided,  # noqa: E402,F401
                        j_star, readout_class, load_runs, r4_runs)
import grid_r6 as G  # noqa: E402

MIN_PAIRS = 30


# ---------------------------------------------------------------- decision rules
def decide_G(n_use, n, p):
    """H6: share of released runs (G2) using a thought among evaluable seeds, and the exact one-sided
    McNemar test against the control (H) on the same seeds."""
    if n < MIN_PAIRS:
        return "not evaluable"
    share = n_use / n
    if share >= 0.90 and p < 0.05:
        return "supported"
    if share < 0.70:
        return "falsified"
    return "partial"


def decide_S6(n_same, n):
    """S6: the control keeps its R4 status (use / middle / bypass) after the warm restart."""
    if n < MIN_PAIRS:
        return "not evaluable"
    share = n_same / n
    if share >= 0.90:
        return "holds"
    if share < 0.75:
        return "fails"
    return "inconclusive"


def manipulation_ok(r):
    """G1 run counts for H6 only if it converged with the block on and used a thought."""
    return bool(r["converged"] and isr_any(r["isr"]) > USE)


def eot_attn_to_x(r):
    """Largest per-head mean attention from the answer position to x, over layers."""
    return max(v["EOT"] for v in r["attn_to_x_maxhead"].values())


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir, r5dir):
    R4 = r4_runs(r4dir)
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("G1", "G2", "H")}
    D = load_runs(os.path.join(r5dir, "D", "runs")) if r5dir else {}
    res = {"checks": {"runs": {a: {"expected": 36, "found": len(v)} for a, v in arms.items()}}}
    lat = [r for v in arms.values() for r in v.values()]
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in lat)}/{len(lat)}"
    res["checks"]["G1_block_on"] = all(r["config"]["block_start"] for r in arms["G1"].values())
    res["checks"]["G2_H_block_off"] = all(not r["config"]["block_start"] for a in ("G2", "H") for r in arms[a].values())

    rows = []
    for L, k in G.CELLS:
        for s in G.SEEDS:
            g1 = arms["G1"].get(G.g1_name(L, k, s))
            g2 = arms["G2"].get(G.g2_name(L, k, s))
            h = arms["H"].get(G.h_name(L, k, s))
            r4 = R4.get((L, k, "latent", s))
            d = D.get(f"L{L}_k{k}_latent_s{s}_warm")
            st = lambda r: status(isr_any(r["isr"]), r["converged"]) if r else "missing"   # noqa: E731
            rows.append({"cell": f"L{L}k{k}", "seed": s, "G1": st(g1), "G1_ok": bool(g1 and manipulation_ok(g1)),
                         "G2": st(g2), "H": st(h), "R4": st(r4), "D": st(d),
                         "G2_isr_any": isr_any(g2["isr"]) if g2 else None,
                         "H_isr_any": isr_any(h["isr"]) if h else None})
    res["runs"] = rows

    # ---- manipulation check
    g1 = list(arms["G1"].values())
    res["manipulation"] = {"G1_converged": f"{sum(r['converged'] for r in g1)}/{len(g1)}",
                           "G1_converged_and_using": f"{sum(manipulation_ok(r) for r in g1)}/{len(g1)}",
                           "G1_isr1_median": float(np.median([r["isr"]["1"] for r in g1])) if g1 else None}

    # ---- H6
    ev = [x for x in rows if x["G1_ok"] and x["G2"] not in ("missing", "not_converged")
          and x["H"] not in ("missing", "not_converged")]
    n = len(ev)
    g_use = sum(x["G2"] == "use" for x in ev)
    h_use = sum(x["H"] == "use" for x in ev)
    g_only = sum(x["G2"] == "use" and x["H"] != "use" for x in ev)
    h_only = sum(x["H"] == "use" and x["G2"] != "use" for x in ev)
    p = mcnemar_one_sided(g_only, h_only)
    res["H6"] = {"n_evaluable": n, "G2_use": g_use, "share": g_use / n if n else None, "wilson": wilson(g_use, n),
                 "H_use_same_seeds": h_use, "discordant_G2_only": g_only, "discordant_H_only": h_only,
                 "mcnemar_p_one_sided": p, "verdict": decide_G(g_use, n, p),
                 "G2_status_counts": dict(Counter(x["G2"] for x in ev)),
                 "excluded": {"G1_failed_manipulation": sum(not x["G1_ok"] for x in rows),
                              "G2_not_converged_or_missing": sum(x["G2"] in ("missing", "not_converged") for x in rows),
                              "H_not_converged_or_missing": sum(x["H"] in ("missing", "not_converged") for x in rows)}}

    # ---- S6: the control keeps its R4 status
    both = [x for x in rows if x["H"] not in ("missing", "not_converged") and x["R4"] not in ("missing", "not_converged")]
    same = sum(x["H"] == x["R4"] for x in both)
    res["S6"] = {"n": len(both), "same_status_as_R4": same, "share": same / len(both) if both else None,
                 "verdict": decide_S6(same, len(both))}

    # ---- descriptive
    per = {}
    for L, k in G.CELLS:
        c = f"L{L}k{k}"
        rr = [x for x in rows if x["cell"] == c]
        per[c] = {a: sum(x[a] == "use" for x in rr) for a in ("R4", "D", "H", "G2", "G1")}
        per[c]["n"] = len(rr)
    desc = {"use_by_cell_and_start": per,
            "use_total": {a: sum(x[a] == "use" for x in rows) for a in ("R4", "D", "H", "G2", "G1")}}
    for a in ("G2", "H"):
        ws = [r["warm_start_acc"] for r in arms[a].values() if "warm_start_acc" in r]
        if ws:
            desc[f"{a}_loaded_model_acc_median"] = {t: float(np.median([w[t] for w in ws])) for t in ("T0", "Tk", "Tk_blocked")}
    steps = {a: [r["curriculum_log"][-1]["steps"] for r in arms[a].values()] for a in arms}
    desc["curriculum_steps_median"] = {a: float(np.median(v)) for a, v in steps.items() if v}
    stage = Counter()
    for r in arms["G2"].values():
        for e in r["curriculum_log"]:
            if "isr" in e:
                stage[f"stage{e['stage_kmax']}_{status(isr_any(e['isr']))}"] += 1
    desc["G2_stage_end_status"] = dict(sorted(stage.items()))
    reads = {}
    for a in ("G1", "G2", "H"):
        cnt = Counter()
        for r in arms[a].values():
            if manipulation_ok(r) if a == "G1" else (r["converged"] and isr_any(r["isr"]) > USE):
                j = j_star(r["isr"])
                cnt[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
        reads[a] = dict(sorted(cnt.items()))
    desc["cross_readout_users_jstar_by_mhat"] = reads
    keep = []
    for L, k in G.CELLS:
        for s in G.SEEDS:
            a1, a2 = arms["G1"].get(G.g1_name(L, k, s)), arms["G2"].get(G.g2_name(L, k, s))
            if a1 and a2 and manipulation_ok(a1) and a2["converged"] and isr_any(a2["isr"]) > USE:
                j1, j2 = j_star(a1["isr"]), j_star(a2["isr"])
                keep.append((j1 == j2, a1["isr_cross"][str(j1)]["m_hat"] == a2["isr_cross"][str(j2)]["m_hat"]))
    desc["G2_users_same_jstar_and_mhat_as_G1"] = {"n": len(keep), "same_jstar": sum(a for a, _ in keep),
                                                  "same_mhat": sum(b for _, b in keep)}
    att = {}
    for a in ("G1", "G2", "H"):
        for grp in ("use", "bypass"):
            v = [eot_attn_to_x(r) for r in arms[a].values()
                 if status(isr_any(r["isr"]), r["converged"]) == grp and "attn_to_x_maxhead" in r]
            if v:
                att[f"{a}_{grp}"] = {"n": len(v), "median": float(np.median(v))}
    desc["answer_attention_to_x_maxhead"] = att
    res["descriptive"] = desc
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r6"))
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--r5", default=os.path.join(ROOT, "results_r5"))
    a = p.parse_args()
    res = analyze(a.root, a.r4, a.r5)
    with open(os.path.join(a.root, "analysis_r6.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for key in ("checks", "manipulation", "H6", "S6", "descriptive"):
        print(key, json.dumps(res[key], default=str)[:1500])


if __name__ == "__main__":
    main()
