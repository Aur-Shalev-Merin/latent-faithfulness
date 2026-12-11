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

    path = os.path.join(R4.ROOT, "results_r4", "exploratory_r4.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(json.dumps({k: out[k] for k in ("diagonal_L_eq_kstar", "off_diagonal_L_gt_kstar", "mean_ablation")},
                     indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
