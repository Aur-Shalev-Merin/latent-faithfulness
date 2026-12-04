"""Exploratory follow-ups to R3 (NOT preregistered; no decision depends on them).

Written after the R3 results were seen. Writes results_r3/exploratory_r3.json and
results_r3/figures/figR3_4_exploratory.png.

Usage: python src/explore_r3.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import analyze_r2 as Q  # noqa: E402
import analyze_r3 as T  # noqa: E402

plt = A.plt
ROOT = A.ROOT
OUT = os.path.join(ROOT, "results_r3")
ROUNDS = {"Phase 1": os.path.join(ROOT, "results", "summary.csv"),
          "R1": os.path.join(ROOT, "results_r1", "summary.csv"),
          "R2": os.path.join(ROOT, "results_r2", "summary.csv"),
          "R3": os.path.join(OUT, "summary.csv")}
BANDS = (("b>=0.999", 0.999, 9.0), ("0.99<=b<0.999", 0.99, 0.999), ("b<0.99", -1.0, 0.99))


def frac(s):
    return f"{int(s.sum())}/{len(s)}"


def kgroup(k):
    return "k*=1" if k == 1 else "k*>=2"


def by_median(df):
    """Cell baseline summary with base_mean replaced by the cell MEDIAN (post hoc alternative)."""
    g = df[df.cond == "baseline"].groupby(["L", "kstar"]).acc
    return g.median().rename("base_mean").reset_index()


def main():
    ex = {"note": "post hoc; written after the R3 results were seen. No decision depends on anything here."}
    r3 = T.in_cells(pd.read_csv(ROUNDS["R3"]))
    base = T.cell_baseline(r3)
    lat = T.label(r3, base)
    lat["kg"] = lat.kstar.map(kgroup)
    used = lat.isr_max > T.HI

    # 1. where the cell means below 0.999 come from: individual baselines below 0.999, with their training steps
    b = r3[r3.cond == "baseline"]
    rows = {}
    for (L, k), g in b.groupby(["L", "kstar"]):
        low = g[g.acc < 0.999].sort_values("acc")
        rows[f"L{L}k{k}"] = {"mean": round(float(g.acc.mean()), 5), "median": round(float(g.acc.median()), 5),
                             "n_below_0.999": int(len(low)),
                             "low_runs (seed, acc, steps)": [(int(s), round(float(a), 4), int(st))
                                                             for s, a, st in zip(low.seed, low.acc, low.steps)]}
    ex["R3_baseline_runs_below_0.999"] = rows
    ex["R3_baseline_acc_by_training_steps"] = {int(s): {"n": int(len(g)), "mean_acc": round(float(g.acc.mean()), 4),
                                                        "n_below_0.999": int((g.acc < 0.999).sum())}
                                               for s, g in b.groupby("steps")}

    # 2. zone x k* split of thought use in R3 (preregistered zones from cell means)
    ex["R3_zone_by_kstar_used"] = {f"{z} {kg}": frac(used[(lat.zone == z) & (lat.kg == kg)])
                                   for z in ("P", "N", "B") for kg in ("k*=1", "k*>=2")}
    nn =lat[(lat.zone == "N") & (lat.kg == "k*>=2")]
    ex["R3_zone_N_without_kstar1_cells"] = {"used": frac(nn.isr_max > T.HI),
                                            "share": float((nn.isr_max > T.HI).mean()),
                                            "cells": sorted({f"L{L}k{k}" for L, k in zip(nn.L, nn.kstar)})}

    # 3. every round, the 13 R3 cells, zones from each round's own cell means: thought use by band and k* group
    allr = {}
    k1_all = []
    for r, p in ROUNDS.items():
        d = pd.read_csv(p)
        k1 = d[(d.cond == "latent") & d.converged & (d.kstar == 1) & (d.L > 1)]
        k1_all.append(k1)
        d = T.in_cells(d)
        if d.empty:
            continue
        ll = T.label(d, T.cell_baseline(d))
        ll["round"] = r
        allr[r] = ll
    pooled = pd.concat(allr.values())
    tab = {}
    for kg in ("k*=1", "k*>=2"):
        for name, lo, hi in BANDS:
            s = pooled[(pooled.kstar.map(kgroup) == kg) & (pooled.base_mean >= lo) & (pooled.base_mean < hi)]
            tab[f"{kg} {name}"] = {r: frac(g.isr_max > T.HI) for r, g in s.groupby("round", sort=False)}
            tab[f"{kg} {name}"]["all rounds"] = frac(s.isr_max > T.HI)
    ex["all_rounds_13_cells_used_by_kstar_and_band"] = tab
    # PREREG_R2's Q1 (b >= 0.99: share bypassing, ISR_any < 0.3) per round, with and without the one-hop cells
    ex["prereg_r2_Q1_by_round_with_and_without_kstar1"] = {
        r: {"all cells": frac(g[g.base_mean >= 0.99].isr_max < T.LO),
            "k*>=2 only": frac(g[(g.base_mean >= 0.99) & (g.kstar >= 2)].isr_max < T.LO)}
        for r, g in pooled.groupby("round", sort=False)}
    s = pooled[pooled.base_mean >= 0.99]
    ex["prereg_r2_Q1_by_round_with_and_without_kstar1"]["all rounds"] = {
        "all cells": frac(s.isr_max < T.LO), "k*>=2 only": frac(s[s.kstar >= 2].isr_max < T.LO)}
    k1_all = pd.concat(k1_all)
    ex["kstar1_latent_runs_ever_using_a_thought"] = {"used": frac(k1_all.isr_max > T.HI),
                                                     "max_isr_any": round(float(k1_all.isr_max.max()), 4),
                                                     "scope": "all rounds, all L >= 2, converged k*=1 latent runs"}

    # 4. zones from the cell MEDIAN baseline instead of the mean (same rules otherwise)
    med = by_median(r3)
    latm = T.label(r3, med)
    pm = T.primary(latm)
    ex["R3_rules_with_median_zones"] = {k: pm[k] for k in ("n_P", "n_N", "n_B", "A1", "A2", "KA", "KB", "verdict")}
    ex["R3_rules_with_median_zones"].update({
        "A1_frac": pm["A1_detail"]["frac"], "P_used": f"{pm['P_used']['hits']}/{pm['P_used']['n']}",
        "N_used": f"{pm['N_used']['hits']}/{pm['N_used']['n']}", "fisher_p": pm["fisher_one_sided_p"],
        "zone_P_cells": sorted({f"L{L}k{k}" for L, k in zip(latm[latm.zone == 'P'].L, latm[latm.zone == 'P'].kstar)}),
        "zone_P_users_by_cell": {f"L{L}k{k}": frac(g.isr_max > T.HI)
                                 for (L, k), g in latm[latm.zone == "P"].groupby(["L", "kstar"])}})

    # 5. within k* >= 2 only: is thought use graded in the baseline? (cell level and run level, R3)
    c2 = T.cell_shares(lat[lat.kg == "k*>=2"]).merge(base, on=["L", "kstar"]).merge(
        med.rename(columns={"base_mean": "base_median"}), on=["L", "kstar"])
    sp_mean = spearmanr(c2.base_mean, c2.share_used)
    ex["R3_kstar_ge2_cells"] = {
        "cells": [{"cell": f"L{int(r.L)}k{int(r.kstar)}", "base_mean": round(float(r.base_mean), 4),
                   "base_median": round(float(r.base_median), 4), "share_used": round(float(r.share_used), 3),
                   "n_conv": int(r.n_conv)} for _, r in c2.iterrows()],
        "spearman_base_mean_vs_share_used": {"rho": float(sp_mean.statistic), "p_two_sided": float(sp_mean.pvalue),
                                             "n_cells": int(len(c2))}}
    hi_mean = lat[(lat.kg == "k*>=2") & (lat.base_mean >= 0.99)]
    lo_mean = lat[(lat.kg == "k*>=2") & (lat.base_mean < 0.99)]
    ft = fisher_exact([[int((lo_mean.isr_max > T.HI).sum()), int((lo_mean.isr_max <= T.HI).sum())],
                       [int((hi_mean.isr_max > T.HI).sum()), int((hi_mean.isr_max <= T.HI).sum())]],
                      alternative="greater")
    ex["R3_kstar_ge2_b_below_vs_above_0.99"] = {"b<0.99 used": frac(lo_mean.isr_max > T.HI),
                                                "0.99<=b used": frac(hi_mean.isr_max > T.HI),
                                                "fisher_one_sided_p": float(ft.pvalue)}

    json.dump(ex, open(os.path.join(OUT, "exploratory_r3.json"), "w"), indent=1, default=float)

    # figure: R3 cells, mean-based (preregistered) vs median-based x, k* = 1 vs k* >= 2
    cs = T.cell_shares(lat).merge(base, on=["L", "kstar"]).merge(med.rename(columns={"base_mean": "base_median"}),
                                                                 on=["L", "kstar"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, col, title in ((axes[0], "base_mean", "zones from the cell mean (preregistered)"),
                           (axes[1], "base_median", "zones from the cell median (post hoc)")):
        T._zones(ax)
        rng = np.random.default_rng(4)
        x = np.clip(1 - cs[col], T.E_FLOOR, None) * np.exp(rng.uniform(-0.08, 0.08, len(cs)))
        one = (cs.kstar == 1).values
        ax.scatter(x[one], cs.share_used[one], s=46, marker="o", facecolor=A.SURFACE, edgecolor=A.INK2, linewidth=1.2,
                   zorder=3, label="k* = 1 (one hop)")
        ax.scatter(x[~one], cs.share_used[~one], s=46, marker="o", color="#2a78d6", edgecolor=A.SURFACE,
                   linewidth=0.8, zorder=3, label="k* ≥ 2")
        for xi, (_, r) in zip(x[~one], cs[~one].iterrows()):
            ax.annotate(f"L{int(r.L)}k{int(r.kstar)}", (xi, r.share_used), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, color=A.INK2)
        ax.set_ylim(-0.04, 1.1)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("1 − cell baseline accuracy (log; ≤ 0.0001 at 0.0001)", fontsize=8)
    axes[0].set_ylabel("share of converged latent runs\nwith ISR_any > 0.7")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    fig.suptitle("Exploratory: R3 thought use by cell; open circles are one-hop cells", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "figR3_4_exploratory.png"))
    plt.close(fig)
    print(json.dumps(ex, indent=1, default=float))


if __name__ == "__main__":
    with Q.r2_layers():
        main()
