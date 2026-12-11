"""Round 5 descriptive tables (PREREG_R5.md, the "Descriptive" item of each arm).

Written after the grid finished and after src/analyze_r5.py had been run, so these numbers carry no
preregistered decision rule. Everything here is listed as descriptive in PREREG_R5.md, except the
items under "not in the prereg", which are labelled as such in the output.

Usage: python src/describe_r5.py   ->  results_r5/descriptive_r5.json
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import analyze_r5 as A5  # noqa: E402
import grid_r5 as G  # noqa: E402

USE, BYPASS = A5.USE, A5.BYPASS
isr_any, status, j_star, readout_class = A5.isr_any, A5.status, A5.j_star, A5.readout_class


def r4_zones(r4dir):
    cells = json.load(open(os.path.join(r4dir, "analysis_r4.json")))["descriptive"]["cells"]
    return {c["cell"]: c for c in cells}


def describe(root, r4dir):
    R4 = A5.r4_runs(r4dir)
    Z4 = r4_zones(r4dir)
    arms = {a: A5.load_runs(os.path.join(root, a, "runs")) for a in ("A", "B", "D", "E")}
    cross = A5.load_runs(os.path.join(root, "F_cross_r4"))
    out = {"note": "descriptive only; computed after the preregistered analysis had been run"}

    # ------------------------------------------------------------ A
    A = arms["A"]
    d = {}
    step_mats = []
    for L, k in G.A_CELLS:
        cell = f"L{L}k{k}"
        st = Counter()
        M = np.full((5, 5), np.nan)
        for ii, i in enumerate(G.A_SEEDS):
            for dd, s in enumerate(G.A_SEEDS):
                r = A[f"L{L}_k{k}_latent_s{s}_i{i}"]
                st[status(isr_any(r["isr"]), r["converged"])] += 1
                M[ii, dd] = r["curriculum_log"][-1]["steps"]
        step_mats.append(M / np.median(M))
        diag = [status(isr_any(A[f"L{L}_k{k}_latent_s{s}_i{s}"]["isr"]),
                       A[f"L{L}_k{k}_latent_s{s}_i{s}"]["converged"]) for s in G.A_SEEDS]
        c4 = Z4[cell]
        d[cell] = {"r5_counts": dict(st),
                   "r5_use_share_of_classified": st["use"] / (st["use"] + st["bypass"]),
                   "r4_end_of_curriculum_used_bypassed": [c4["used_snap"], c4["bypassed_snap"]],
                   "r4_final_used_bypassed": [c4["used"], c4["bypassed"]],
                   "diagonal_i_eq_d_status": dict(zip(map(str, G.A_SEEDS), diag)),
                   "curriculum_steps_rows_init_cols_data": M.astype(int).tolist()}
    pt = A5.perm_test(step_mats)
    xr = Counter()
    for r in A.values():
        if r["converged"] and isr_any(r["isr"]) > USE:
            j = j_star(r["isr"])
            xr[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
    out["A"] = {"per_cell": d,
                "curriculum_length_follows": {
                    "what": "eta2 of curriculum steps (each cell divided by its median), rows = init, "
                            "cols = data, same permutation scheme as H5a; all 75 runs",
                    **{k: v for k, v in pt.items()}},
                "cross_readout_users_jstar_by_mhat": dict(sorted(xr.items()))}

    # ------------------------------------------------------------ B
    B = arms["B"]
    rows = []
    for name, r in sorted(B.items()):
        c = r["config"]
        grp = "user" if r["snapshot"]["isr_max"] > USE else "bypasser"
        rows.append({"name": name, "group": grp, "isr_snapshot": r["snapshot"]["isr_max"],
                     "isr_extra": [isr_any(e["isr"]) for e in r["extra_isr_log"]],
                     "acc_extra": [e["acc"] for e in r["extra_isr_log"]],
                     "isr_end_full": isr_any(r["isr"]), "acc_end_full": r["acc_at_kstar"],
                     "converged_end": r["converged"]})
    grp = {}
    for g in ("user", "bypasser"):
        a = np.array([x["isr_snapshot"] for x in rows if x["group"] == g])
        b = np.array([x["isr_end_full"] for x in rows if x["group"] == g])
        grp[g] = {"n": int(len(a)), "mean_change": float((b - a).mean()),
                  "rose": int((b > a).sum()), "fell": int((b < a).sum()),
                  "wilcoxon_two_sided_p": float(stats.wilcoxon(b, a).pvalue) if np.any(b != a) else 1.0}
    out["B"] = {"runs": rows, "by_group": grp,
                "acc_below_0.99_at_any_extra_checkpoint": [x["name"] for x in rows
                                                           if min(x["acc_extra"]) < 0.99]}

    # ------------------------------------------------------------ C (descriptive, not in the prereg:
    # stage-3 status of the arm-A runs that finish at k*=4, and where eventual users first use)
    first_use = Counter()
    for r in A.values():
        if not r["converged"] or isr_any(r["isr"]) <= USE:
            continue
        stg = next((e["stage_kmax"] for e in r["curriculum_log"] if "isr" in e and isr_any(e["isr"]) > USE), "end only")
        first_use[f"k*={r['config']['kstar']}: first used at stage {stg}"] += 1
    back = sum(1 for r in A.values() for a, b in zip(r["curriculum_log"], r["curriculum_log"][1:])
               if "isr" in a and "isr" in b and isr_any(a["isr"]) > USE and isr_any(b["isr"]) < BYPASS)
    out["C_not_in_prereg"] = {"arm_A_users_first_stage_with_use": dict(sorted(first_use.items())),
                              "arm_A_stage_to_next_stage_use_to_bypass": back}

    # ------------------------------------------------------------ D
    D = arms["D"]
    per = {}
    for L, k in G.A_CELLS:
        cell = f"L{L}k{k}"
        rs = [r for r in D.values() if (r["config"]["L"], r["config"]["kstar"]) == (L, k)]
        w = [r["curriculum_log"][-1]["steps"] for r in rs]
        s = [R4[(L, k, "latent", r["config"]["seed"])]["snapshot"]["curriculum_steps"] for r in rs]
        bl = [R4[(L, k, "baseline", r["config"]["seed"])]["snapshot"]["curriculum_steps"] for r in rs]
        per[cell] = {"warm_use_final": sum(isr_any(r["isr"]) > USE for r in rs if r["converged"]),
                     "scratch_use_final_same_seeds": sum(R4[(L, k, "latent", r["config"]["seed"])]["converged"]
                                                         and isr_any(R4[(L, k, "latent", r["config"]["seed"])]["isr"]) > USE
                                                         for r in rs),
                     "warm_acc_before_training_T0_median": float(np.median([r["warm_start_acc"]["T0"] for r in rs])),
                     "warm_acc_before_training_Tk_median": float(np.median([r["warm_start_acc"]["Tk"] for r in rs])),
                     "warm_acc_before_training_Tk_range": [float(min(r["warm_start_acc"]["Tk"] for r in rs)),
                                                           float(max(r["warm_start_acc"]["Tk"] for r in rs))],
                     "curriculum_steps_median_warm": float(np.median(w)),
                     "curriculum_steps_median_scratch_latent": float(np.median(s)),
                     "curriculum_steps_median_scratch_baseline": float(np.median(bl)),
                     "max_isr_any_final_warm": float(max(isr_any(r["isr"]) for r in rs)),
                     "acc_final_min_warm": float(min(r["acc_at_kstar"] for r in rs))}
    warm_users = []
    for r in D.values():
        if r["converged"] and isr_any(r["isr"]) > USE:
            c = r["config"]
            s4 = R4[(c["L"], c["kstar"], "latent", c["seed"])]
            warm_users.append({"name": r["name"], "isr_any": isr_any(r["isr"]),
                               "scratch_status_same_seed": status(isr_any(s4["isr"]), s4["converged"]),
                               "jstar_mhat": r["isr_cross"][str(j_star(r["isr"]))]["m_hat"]})
    w_all = [r["curriculum_log"][-1]["steps"] for r in D.values()]
    s_all = [R4[(r["config"]["L"], r["config"]["kstar"], "latent", r["config"]["seed"])]["snapshot"]["curriculum_steps"]
             for r in D.values()]
    out["D"] = {"per_cell": per, "warm_users": warm_users,
                "curriculum_steps_warm_vs_scratch_latent": {
                    "median_warm": float(np.median(w_all)), "median_scratch": float(np.median(s_all)),
                    "warm_shorter": int(sum(a < b for a, b in zip(w_all, s_all))),
                    "warm_longer": int(sum(a > b for a, b in zip(w_all, s_all))),
                    "wilcoxon_two_sided_p": float(stats.wilcoxon(w_all, s_all).pvalue)}}

    # ------------------------------------------------------------ E
    E = arms["E"]
    ce = {}
    for L, k in G.E_CELLS:
        lat = [r for r in E.values() if (r["config"]["L"], r["config"]["kstar"], r["config"]["cond"]) == (L, k, "latent")]
        base = [r for r in E.values() if (r["config"]["L"], r["config"]["kstar"], r["config"]["cond"]) == (L, k, "baseline")]
        ce[f"L{L}k{k}"] = {"baseline_final_acc": sorted(round(r["acc_at_kstar"], 4) for r in base),
                           "latent_final_acc_min": float(min(r["acc_at_kstar"] for r in lat)),
                           "latent_isr_any_min": float(min(isr_any(r["isr"]) for r in lat)),
                           "latent_ablation_mean_drop_median": float(np.median([max(r["ablation_mean_drop"].values()) for r in lat]))
                           if isinstance(lat[0]["ablation_mean_drop"], dict) else None}
    out["E"] = ce

    # ------------------------------------------------------------ F
    rows, byp_A, byp_other = [], [], []
    for name, r in cross.items():
        c = r["config"]
        L, k, s = c["L"], c["kstar"], c["seed"]
        r4 = R4[(L, k, "latent", s)]
        if not r4["converged"]:
            continue
        a = isr_any(r4["isr"])
        if a < BYPASS:
            byp_A.append(min(v["shares"]["A"] for v in r["isr_cross"].values()))
            byp_other.append(max(v["shares"]["other"] for v in r["isr_cross"].values()))
            continue
        if a <= USE:
            continue
        j = j_star(r4["isr"])
        x = r["isr_cross"][str(j)]
        m = x["m_hat"]
        prow = r4["probe"][j - 1]
        top = max([i for i, v in enumerate(prow) if v >= 0.9], default=None)
        rows.append({"cell": f"L{L}k{k}", "zone": Z4[f"L{L}k{k}"]["zone"], "seed": s, "j": j, "m_hat": m,
                     "share_m_hat": x["shares"][str(m)] if m is not None else None,
                     "share_A": x["shares"]["A"], "clean_both_correct": x["clean_both_correct"],
                     "probe_top_hop_0.9": top})
    agree = Counter()
    for x in rows:
        if x["m_hat"] is None or x["probe_top_hop_0.9"] is None:
            agree["n/a"] += 1
        elif x["m_hat"] == x["probe_top_hop_0.9"]:
            agree["equal"] += 1
        elif x["m_hat"] < x["probe_top_hop_0.9"]:
            agree["m_hat below probe"] += 1
        else:
            agree["m_hat above probe"] += 1
    zp = Counter(readout_class(x["m_hat"]) for x in rows if x["zone"] == "P")
    mj = Counter("m_hat = j" if x["m_hat"] == x["j"] else ("m_hat > j" if x["m_hat"] > x["j"] else "m_hat < j")
                 for x in rows if x["m_hat"] is not None)
    out["F"] = {"n_users": len(rows),
                "share_of_m_hat_at_jstar": {"median": float(np.median([x["share_m_hat"] for x in rows])),
                                            "min": float(min(x["share_m_hat"] for x in rows))},
                "share_A_at_jstar_median": float(np.median([x["share_A"] for x in rows])),
                "clean_both_correct_at_jstar": {"median": float(np.median([x["clean_both_correct"] for x in rows])),
                                                "min": float(min(x["clean_both_correct"] for x in rows))},
                "m_hat_vs_probe_top_hop": dict(agree),
                "m_hat_vs_j": dict(mj),
                "zone_P_users": dict(zp),
                "bypassers": {"n": len(byp_A), "min_share_A_median": float(np.median(byp_A)),
                              "min_share_A_minimum": float(min(byp_A)),
                              "n_min_share_A_at_least_0.9": int(sum(v >= 0.9 for v in byp_A)),
                              "max_share_other_max": float(max(byp_other))},
                "users": rows}
    return out


def main():
    res = describe(os.path.join(ROOT, "results_r5"), os.path.join(ROOT, "results_r4"))
    with open(os.path.join(ROOT, "results_r5", "descriptive_r5.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for k, v in res.items():
        if isinstance(v, dict):
            v = {a: b for a, b in v.items() if a not in ("runs", "users", "per_cell")}
        print(k, json.dumps(v, default=str)[:1800])


if __name__ == "__main__":
    main()
