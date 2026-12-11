"""Exploratory (post hoc) numbers for R4, used in REPORT_R4.md and the paper.

Nothing here was preregistered and no decision depends on it.
python src/explore_r4.py  ->  results_r4/exploratory_r4.json
"""
import json
import os
import sys

import numpy as np
from scipy.stats import fisher_exact, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_r4 as R4  # noqa: E402


def frac(s):
    return {"hits": int(s.sum()), "n": int(len(s)), "frac": float(s.mean()) if len(s) else float("nan")}


def main():
    df, _ = R4.load(os.path.join(R4.ROOT, "results_r4", "runs"))
    df = R4.in_cells(df)
    base = R4.cell_baseline(df)
    lat = R4.label(df, base)
    used, byp = lat.isr > R4.HI, lat.isr < R4.LO
    out = {}

    # thought use by depth L and hops k*
    out["use_by_L_kstar"] = {f"L{L}k{k}": frac(used[(lat.L == L) & (lat.kstar == k)])
                             for L, k in R4.CELLS}
    diag, off = lat.L == lat.kstar, lat.L > lat.kstar
    out["diagonal_L_eq_kstar"] = frac(used[diag])
    out["off_diagonal_L_gt_kstar"] = frac(used[off])
    out["off_diagonal_by_kstar"] = {int(k): frac(used[off & (lat.kstar == k)]) for k in (2, 3, 4)}

    # zone N vs zone P (confounded with the structure above)
    n, p = lat.zone == "N", lat.zone == "P"
    tab = [[int(used[n].sum()), int((~used[n]).sum())], [int(used[p].sum()), int((~used[p]).sum())]]
    out["fisher_N_gt_P_one_sided"] = {"table": tab, "p": float(fisher_exact(tab, alternative="greater").pvalue)}

    # zone-P share using a thought with each cell left out
    loo = {}
    for c in sorted(set(zip(lat[p].L, lat[p].kstar))):
        keep = p & ~((lat.L == c[0]) & (lat.kstar == c[1]))
        loo[f"L{c[0]}k{c[1]}"] = float(used[keep].mean())
    out["zone_P_share_used_leave_one_cell_out"] = {"min": min(loo.values()), "by_cell": loo}

    # bimodality of ISR_any
    out["isr_any_below_0.1_or_above_0.9"] = frac((lat.isr < 0.1) | (lat.isr > 0.9))

    # second causal check: mean ablation of the most important thought
    drop = lat[[c for c in lat.columns if c.startswith("abl_mean_drop_j")]].max(axis=1)
    abl_acc = lat.acc - drop
    sp = spearmanr(lat.isr, drop)
    out["mean_ablation"] = {
        "spearman_isr_any_vs_max_drop": {"rho": float(sp.statistic), "p": float(sp.pvalue), "n": int(len(lat))}}
    for name, m in (("users", used), ("bypassers", byp), ("zone_P_users", p & used), ("zone_P_bypassers", p & byp)):
        d = drop[m]
        out["mean_ablation"][name] = {
            "n": int(m.sum()), "drop_median": float(d.median()), "drop_min": float(d.min()),
            "drop_max": float(d.max()), "ablated_acc_median": float(abl_acc[m].median()),
            "majority_answer_acc_median": float(lat.chance[m].median()),
            "n_drop_gt_0.2": int((d > 0.2).sum()), "n_drop_lt_0.02": int((d < 0.02).sum())}

    # runs whose ISR_any moved between the end of the curriculum and the final point
    both = df[(df.cond == "latent") & df.converged.astype(bool) & df.snap_converged.astype(bool)]
    mv = both[(both.snap_isr_max.between(0.1, 0.7)) | (both.isr_max.between(0.1, 0.7))]
    out["runs_in_middle_band_at_either_point"] = [
        {"name": r.name_, "snapshot": float(r.snap_isr_max), "final": float(r.isr_max)}
        for r in mv.rename(columns={"name": "name_"}).itertuples()]

    # twin baseline: share of tied (exactly 1.000) baselines in mixed cells
    b = df[(df.cond == "baseline") & ~((df.L == 2) & (df.kstar == 2))]
    out["twin_baselines_at_1.000_in_mixed_cells"] = frac(b.acc >= 1.0)

    out.update(after_feedback())

    path = os.path.join(R4.ROOT, "results_r4", "exploratory_r4.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(json.dumps({k: out[k] for k in ("diagonal_L_eq_kstar", "off_diagonal_L_gt_kstar", "mean_ablation")},
                     indent=1))
    print("wrote", path)


def after_feedback():
    """Post hoc checks added after an outside review of the draft (not preregistered; R4 data only)."""
    import glob
    from scipy.stats import mannwhitneyu, wilcoxon, binomtest
    runs = {}
    for f in glob.glob(os.path.join(R4.ROOT, "results_r4", "runs", "*.json")):
        r = json.load(open(f))
        c = r["config"]
        runs[(c["L"], c["kstar"], c["cond"], c["seed"])] = r
    cells = sorted({(L, k) for L, k, _, _ in runs})
    res = {}

    # (1) curriculum length of latent users and bypassers relative to the cell's baseline median
    by_k, pooled_u, pooled_b = {}, [], []
    for K in (2, 3, 4):
        u, y = [], []
        for L, k in cells:
            if k != K:
                continue
            bm = float(np.median([runs[(L, k, "baseline", s)]["snapshot"]["curriculum_steps"] for s in range(400, 420)]))
            for s in range(400, 420):
                r = runs[(L, k, "latent", s)]
                if not r["converged"]:
                    continue
                m = max(r["isr"].values())
                x = r["snapshot"]["curriculum_steps"] / bm
                if m > 0.7:
                    u.append(x)
                elif m < 0.3:
                    y.append(x)
        mw = mannwhitneyu(u, y, alternative="less")
        by_k[K] = {"users_median_ratio": float(np.median(u)), "n_users": len(u),
                   "bypassers_median_ratio": float(np.median(y)), "n_bypassers": len(y),
                   "mannwhitney_users_less_p": float(mw.pvalue)}
        pooled_u += u
        pooled_b += y
    res["curriculum_steps_relative_to_baseline_median"] = {
        "by_kstar": by_k, "note": "k*=2: every run is at or near the 500-step floor (2 stages x 250 steps)"}

    # (2) continuous change of ISR_any from the snapshot to the final point
    a, b = [], []
    for (L, k, cond, s), r in runs.items():
        if cond == "latent" and r["converged"] and r["snapshot"]["converged"]:
            a.append(r["snapshot"]["isr_max"])
            b.append(max(r["isr"].values()))
    a, b = np.array(a), np.array(b)
    d = b - a
    mid = (a > 0.1) & (a < 0.9)
    res["isr_change_snapshot_to_final"] = {
        "n": int(len(a)), "mean": float(d.mean()), "median": float(np.median(d)),
        "wilcoxon_two_sided_p": float(wilcoxon(b, a).pvalue),
        "snapshot_between_0.1_and_0.9": {"n": int(mid.sum()), "rose": int((d[mid] > 0).sum()),
                                         "fell": int((d[mid] < 0).sum()),
                                         "sign_test_p": float(binomtest(int((d[mid] > 0).sum()), int((d[mid] != 0).sum())).pvalue),
                                         "pairs": [[round(float(x), 3), round(float(y), 3)] for x, y in zip(a[mid], b[mid])]},
        "snapshot_at_most_0.1": {"n": int((a <= 0.1).sum()), "rose_by_more_than_0.05": int(((a <= 0.1) & (d > 0.05)).sum()),
                                 "fell_by_more_than_0.05": int(((a <= 0.1) & (d < -0.05)).sum())},
        "snapshot_at_least_0.9": {"n": int((a >= 0.9).sum()), "rose_by_more_than_0.05": int(((a >= 0.9) & (d > 0.05)).sum()),
                                  "fell_by_more_than_0.05": int(((a >= 0.9) & (d < -0.05)).sum())}}

    # (3) runs below 0.3: does the answer stay A's own answer when a thought is patched?
    mins, oth = [], []
    for (L, k, cond, s), r in runs.items():
        if cond != "latent" or not r["converged"] or max(r["isr"].values()) >= 0.3:
            continue
        mins.append(min(o["A"] / sum(o.values()) for o in r["isr_outcomes"].values()))
        oth.append(max(o["other"] / sum(o.values()) for o in r["isr_outcomes"].values()))
    mins, oth = np.array(mins), np.array(oth)
    res["bypassers_answer_stays_A"] = {
        "n": int(len(mins)), "min_over_thoughts_share_A_median": float(np.median(mins)),
        "min_over_thoughts_share_A_minimum": float(mins.min()), "n_at_least_0.9": int((mins >= 0.9).sum()),
        "max_over_thoughts_share_other_median": float(np.median(oth)), "max_share_other": float(oth.max())}

    # (4) linear probes (stored in every run): what can be read from the most-used thought of a user
    top = {}
    n = n_x = n_f1 = n_f2 = 0
    for (L, k, cond, s), r in runs.items():
        if cond != "latent" or not r["converged"] or max(r["isr"].values()) <= 0.7:
            continue
        j = sorted(r["isr"], key=lambda q: (-r["isr"][q], int(q)))[0]
        row = r["probe"][int(j) - 1]
        n += 1
        n_x += row[0] >= 0.9
        n_f1 += row[1] >= 0.9
        n_f2 += any(v >= 0.9 for v in row[2:])
        hi = max([i for i, v in enumerate(row) if v >= 0.9], default=None)
        top[f"j{j}_top{hi}"] = top.get(f"j{j}_top{hi}", 0) + 1
    res["probes_at_most_used_thought_of_users"] = {
        "n_users": n, "start_node_x_decodable_0.9": n_x, "f(x)_decodable_0.9": n_f1,
        "two_or_more_hops_decodable_0.9": n_f2, "by_thought_and_highest_decodable_hop": dict(sorted(top.items())),
        "caveat": "probes show what is present in a thought, not what the model reads from it"}
    return {"after_feedback": res}


if __name__ == "__main__":
    main()
