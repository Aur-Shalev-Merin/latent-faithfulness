"""Exploratory follow-ups to R2 (NOT preregistered; no decision depends on them).

Written after the R2 results were seen. Writes results_r2/exploratory_r2.json and
results_r2/figures/figR2_4_exploratory_all_rounds.png.

Usage: python src/explore_r2.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import analyze_r2 as Q  # noqa: E402

plt = A.plt
ROOT = A.ROOT
OUT = os.path.join(ROOT, "results_r2")
ROUNDS = {"Phase 1": os.path.join(ROOT, "results", "summary.csv"),
          "R1": os.path.join(ROOT, "results_r1", "summary.csv"),
          "R2": os.path.join(OUT, "summary.csv")}
ROUND_STYLE = {"Phase 1": ("o", "#9ec5f4"), "R1": ("s", "#2a78d6"), "R2": ("D", "#0b3b7a")}
SHARED_L = [2, 3, 4, 6]                      # depths present in every round


def cells(d):
    b = d[d.cond == "baseline"].groupby(["L", "kstar"]).acc.mean().rename("base_mean")
    lat = d[(d.cond == "latent") & d.converged]
    g = lat.groupby(["L", "kstar"]).isr_max
    u = g.apply(lambda s: float((s > 0.7).mean())).rename("share_used")
    n = g.size().rename("n_conv")
    return pd.concat([b, u, n], axis=1).reset_index()


def dstar(c):
    out = {}
    for L, g in c.groupby("L"):
        ok = g.sort_values("kstar").base_mean >= 0.95
        k = 0
        for kk, o in zip(g.sort_values("kstar").kstar, ok):
            if not o:
                break
            k = int(kk)
        out[int(L)] = k
    return out


def gap_rule(lat, ds):
    gap = lat.kstar - lat.L.map(ds)
    ge, le = lat[gap >= 0], lat[gap <= -1]
    return {"D*": ds,
            "R1_share_gap>=0_used": f"{int((ge.isr_max > 0.7).sum())}/{len(ge)}",
            "R1_frac": float((ge.isr_max > 0.7).mean()),
            "R2_share_gap<=-1_bypassed": f"{int((le.isr_max < 0.3).sum())}/{len(le)}",
            "R2_frac": float((le.isr_max < 0.3).mean()),
            "run_agreement": float(((gap >= 0) == (lat.isr_max > 0.7)).mean())}


def main():
    raw = {k: pd.read_csv(p) for k, p in ROUNDS.items()}
    raw = {k: d[d.L > 1] for k, d in raw.items()}
    C = {k: cells(d) for k, d in raw.items()}
    D = {k: dstar(c) for k, c in C.items()}
    lat = {k: d[(d.cond == "latent") & d.converged].merge(C[k][["L", "kstar", "base_mean"]], on=["L", "kstar"])
           for k, d in raw.items()}
    ex = {"note": "post hoc; written after the R2 results were seen"}

    # 1. cell-level agreement across rounds (L = 2, 3, 4, 6)
    m = None
    for k, c in C.items():
        cc = c[c.L.isin(SHARED_L)][["L", "kstar", "base_mean", "share_used"]].rename(
            columns={"base_mean": f"base_{k}", "share_used": f"used_{k}"})
        m = cc if m is None else m.merge(cc, on=["L", "kstar"])
    pairs = [("Phase 1", "R1"), ("Phase 1", "R2"), ("R1", "R2")]
    ex["cell_agreement"] = {f"{a} vs {b}": {"share_used_r": float(pearsonr(m[f"used_{a}"], m[f"used_{b}"])[0]),
                                            "baseline_r": float(pearsonr(m[f"base_{a}"], m[f"base_{b}"])[0])}
                            for a, b in pairs}
    ex["cell_agreement"]["n_cells"] = int(len(m))

    # 2. the cells that decide D*: baseline mean and thought use in each round
    watch = [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (6, 4), (6, 5)]
    ex["boundary_cells"] = {f"L{L}k{k}": {r: {"base_mean": round(float(C[r].query("L==@L and kstar==@k").base_mean.iloc[0]), 4),
                                              "share_used": round(float(C[r].query("L==@L and kstar==@k").share_used.iloc[0]), 3)}
                                          for r in C} for L, k in watch}
    ex["Dstar_by_round"] = D

    # 3. gap rule (PREREG_R1 R1/R2) on R2 data under each round's D*; L = 2, 3, 4, 6 only (no L = 5 D* earlier)
    l2 = lat["R2"][lat["R2"].L.isin(SHARED_L)]
    ex["gap_rule_on_R2_under_each_Dstar"] = {r: gap_rule(l2, {L: D[r][L] for L in SHARED_L}) for r in D}

    # 4. where the zone-S exceptions sit: cell baseline >= 0.999 vs [0.99, 0.999), each round with its own baselines
    rows = {}
    for r, d in lat.items():
        for band, s in (("b>=0.999", d.base_mean >= 0.999), ("0.99<=b<0.999", (d.base_mean >= 0.99) & (d.base_mean < 0.999))):
            dd = d[s]
            rows[f"{r} {band}"] = f"{int((dd.isr_max > 0.7).sum())}/{len(dd)} use a thought"
    ex["zone_S_exceptions_by_band"] = rows

    # 5. paired twin baseline within mixed R2 cells (same eff_seed: same init and data stream)
    r2 = raw["R2"]
    b = r2[r2.cond == "baseline"][["L", "kstar", "seed", "acc"]].rename(columns={"acc": "twin"})
    RR = lat["R2"].merge(b, on=["L", "kstar", "seed"])
    mixed = RR.groupby(["L", "kstar"]).isr_max.apply(lambda s: 0 < (s > 0.7).sum() < len(s))
    w = RR[RR.set_index(["L", "kstar"]).index.isin(mixed[mixed].index)].copy()
    w["twin_c"] = w.twin - w.groupby(["L", "kstar"]).twin.transform("mean")
    sp = spearmanr(w.twin_c, w.isr_max)
    ex["paired_twin_within_mixed_cells"] = {"cells": [f"L{L}k{k}" for L, k in mixed[mixed].index], "n_runs": int(len(w)),
                                            "spearman_rho": float(sp.statistic), "p": float(sp.pvalue)}

    # 6. zone-F runs that do not use their thoughts
    rows = []
    for _, r in lat["R2"][(lat["R2"].base_mean < 0.95) & (lat["R2"].isr_max <= 0.7)].iterrows():
        js = json.load(open(os.path.join(OUT, "runs", r["name"] + ".json")))
        k = int(r.kstar)
        cellb = r2[(r2.cond == "baseline") & (r2.L == r.L) & (r2.kstar == r.kstar)].acc
        rows.append({"name": r["name"], "cell_baseline_mean": float(r.base_mean), "best_baseline_in_cell": float(cellb.max()),
                     "latent_acc": float(r.acc), "isr_any": float(r.isr_max),
                     "isr_by_thought": [round(float(r[f"isr_j{j}"]), 3) for j in range(1, k + 1)],
                     "max_mean_ablation_drop": max(js["ablation_mean_drop"][str(j)] for j in range(1, k + 1)),
                     "max_zero_ablation_drop": max(js["ablation_zero_drop"][str(j)] for j in range(1, k + 1))})
    ex["zone_F_non_users"] = rows

    json.dump(ex, open(os.path.join(OUT, "exploratory_r2.json"), "w"), indent=1, default=float)

    # figure: cell-level thought use against cell baseline error, all three rounds
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.axvspan(Q.E_FLOOR * 0.8, 1 - Q.S_MIN, color="#eef4fc", zorder=0)
    ax.axvspan(1 - Q.F_MAX, 0.6, color="#fdf0e8", zorder=0)
    rng = np.random.default_rng(8)
    for r, c in C.items():
        mk, col = ROUND_STYLE[r]
        x = np.clip(1 - c.base_mean, Q.E_FLOOR, None) * np.exp(rng.uniform(-0.06, 0.06, len(c)))
        ax.scatter(x, c.share_used, s=10 + 5 * c.n_conv, marker=mk, color=col, edgecolor=A.SURFACE, linewidth=0.8,
                   label=f"{r} ({len(c)} cells)", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(Q.E_FLOOR * 0.8, 0.6)
    ax.set_ylim(-0.05, 1.1)
    ax.text(Q.E_FLOOR * 0.9, 1.05, "zone S", color=A.INK2, fontsize=7.5)
    ax.text(1 - Q.F_MAX + 0.003, 1.05, "zone F", color=A.INK2, fontsize=7.5)
    ax.set_xlabel("cell baseline error, 1 − mean baseline accuracy (log; ≤ 0.001 at 0.001)")
    ax.set_ylabel("share of converged latent runs\nwith ISR_any > 0.7")
    ax.set_title("Exploratory: thought use by cell, all three rounds (zones from each round's own baselines)",
                 loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "figR2_4_exploratory_all_rounds.png"))
    plt.close(fig)
    print(json.dumps(ex, indent=1, default=float))


if __name__ == "__main__":
    main()
