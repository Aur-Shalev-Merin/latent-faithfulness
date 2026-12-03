"""Exploratory follow-ups to R1 (NOT preregistered; no decision depends on them).

Writes results_r1/exploratory_r1.json and results_r1/figures/figR1_5_exploratory_baseline_margin.png.

Usage: python src/explore_r1.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402

plt = A.plt
ROOT = A.ROOT
D_P1 = {2: 2, 3: 3, 4: 4, 6: 4}


def cell_table(df):
    b = df[df.cond == "baseline"].groupby(["L", "kstar"]).acc.mean().rename("base_mean")
    lat = df[(df.cond == "latent") & df.converged]
    u = lat.groupby(["L", "kstar"]).isr_max.apply(lambda s: float((s > 0.7).mean())).rename("share_isr_any_gt_0.7")
    return pd.concat([b, u], axis=1).reset_index()


def run_table(df, cells):
    return df[(df.cond == "latent") & df.converged].merge(cells[["L", "kstar", "base_mean"]], on=["L", "kstar"])


def main():
    out_dir = os.path.join(ROOT, "results_r1")
    r1 = pd.read_csv(os.path.join(out_dir, "summary.csv"))
    p1 = pd.read_csv(os.path.join(ROOT, "results", "summary.csv"))
    p1 = p1[p1.L > 1]
    an = json.load(open(os.path.join(out_dir, "analysis_r1.json")))
    d_r1 = {int(k): v for k, v in an["Dstar"].items()}
    c1, cr = cell_table(p1), cell_table(r1)
    R, P = run_table(r1, cr), run_table(p1, c1)
    ex = {}

    # 1. cell-level agreement between the two phases
    m = c1.merge(cr, on=["L", "kstar"], suffixes=("_p1", "_r1"))
    ex["cell_agreement"] = {
        "n_cells": int(len(m)),
        "pearson_share_load_bearing": float(pearsonr(m["share_isr_any_gt_0.7_p1"], m["share_isr_any_gt_0.7_r1"])[0]),
        "pearson_baseline_mean": float(pearsonr(m.base_mean_p1, m.base_mean_r1)[0]),
        "cells": m.round(4).to_dict("records")}

    # 2. which labelling predicts thought use (ISR_any > 0.7) run by run
    def agree(d, pred):
        return float((pred == (d.isr_max > 0.7)).mean())
    rules = {"gap>=0, R1 D*": (agree(R, R.kstar - R.L.map(d_r1) >= 0), None),
             "gap>=0, Phase 1 D*": (agree(R, R.kstar - R.L.map(D_P1) >= 0), agree(P, P.kstar - P.L.map(D_P1) >= 0))}
    for t in (0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999):
        rules[f"cell baseline mean < {t}"] = (agree(R, R.base_mean < t), agree(P, P.base_mean < t))
    ex["run_level_agreement"] = {k: {"R1_runs": v[0], "Phase1_runs": v[1]} for k, v in rules.items()}
    ex["run_level_agreement_note"] = ("post hoc: the baseline-accuracy thresholds were scanned on both datasets, "
                                      "so the best one is optimistically biased")

    # 3. paired twin baseline (same eff_seed: same init and data stream) within mixed cells
    b = r1[r1.cond == "baseline"][["L", "kstar", "seed", "acc"]].rename(columns={"acc": "paired_baseline_acc"})
    RR = R.merge(b, on=["L", "kstar", "seed"])
    mixed = RR.groupby(["L", "kstar"]).isr_max.apply(lambda s: 0 < (s > 0.7).sum() < len(s))
    w = RR[RR.set_index(["L", "kstar"]).index.isin(mixed[mixed].index)].copy()
    w["pb_c"] = w.paired_baseline_acc - w.groupby(["L", "kstar"]).paired_baseline_acc.transform("mean")
    sp = spearmanr(w.pb_c, w.isr_max)
    ex["paired_baseline_within_mixed_cells"] = {"mixed_cells": [f"L{L}k{k}" for L, k in mixed[mixed].index],
                                                "n_runs": int(len(w)), "spearman_rho": float(sp.statistic),
                                                "p": float(sp.pvalue)}

    # 4. bypass at positive gap: latent beats every baseline in its cell without using thoughts
    import glob
    rows = []
    for _, r in R.iterrows():
        gap = r.kstar - d_r1[r.L]
        if gap >= 1 and r.isr_max < 0.3:
            js = json.load(open(os.path.join(out_dir, "runs", r["name"] + ".json")))
            k = int(r.kstar)
            base_max = float(r1[(r1.cond == "baseline") & (r1.L == r.L) & (r1.kstar == r.kstar)].acc.max())
            rows.append({"name": r["name"], "gap": int(gap), "latent_acc": float(r.acc), "isr_any": float(r.isr_max),
                         "max_mean_ablation_drop": max(js["ablation_mean_drop"][str(j)] for j in range(1, k + 1)),
                         "max_zero_ablation_drop": max(js["ablation_zero_drop"][str(j)] for j in range(1, k + 1)),
                         "best_baseline_acc_in_cell": base_max})
    ex["bypass_at_positive_gap"] = rows

    json.dump(ex, open(os.path.join(out_dir, "exploratory_r1.json"), "w"), indent=1, default=float)

    # figure: thought use against the cell's baseline error (log scale), both phases
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    rng = np.random.default_rng(5)
    for ax, (d, title) in zip(axes, [(P, "Phase 1 (seeds 0–2)"), (R, "R1 (seeds 100–105)")]):
        err = np.clip(1 - d.base_mean, 1e-3, None) * np.exp(rng.uniform(-0.08, 0.08, len(d)))
        for L in [2, 3, 4, 6]:
            s = d.L == L
            ax.scatter(err[s], d.isr_max[s], s=26, marker=A.L_MARKERS[L], color=A.L_COLORS[L], edgecolor=A.SURFACE,
                       linewidth=0.9, label=f"L = {L}")
        ax.set_xscale("log")
        ax.axvline(0.05, color=A.ORANGE, linewidth=1.5, zorder=0)
        ax.text(0.052, 1.03, "D* threshold (acc 0.95)", color=A.INK2, fontsize=7.5)
        for t in (0.3, 0.7):
            ax.axhline(t, color=A.GRID, linewidth=1, zorder=0)
        ax.set_xlabel("baseline error in the run's cell: 1 − mean baseline accuracy (log; ≤ 0.001 shown at 0.001)")
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.04, 1.08)
    axes[0].set_ylabel("ISR_any (one point per converged latent run)")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Exploratory: thought use against how close the no-thought baseline is to perfect", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figures", "figR1_5_exploratory_baseline_margin.png"))
    plt.close(fig)
    print(json.dumps({k: v for k, v in ex.items() if k != "cell_agreement"}, indent=1, default=float))


if __name__ == "__main__":
    main()
