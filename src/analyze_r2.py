"""Round R2 analysis. Decision rules follow PREREG_R2.md exactly.

Reads results_r2/runs/*.json and writes results_r2/{summary.csv, cells.csv,
analysis_r2.json, analysis_r2.md, figures/*.png}.

Usage: python src/analyze_r2.py [--runs results_r2/runs] [--out results_r2] [--boot 2000]
"""
import argparse
import json
import math
import os
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import analyze_r1 as R  # noqa: E402

plt = A.plt
ROOT = A.ROOT
LAYERS = [2, 3, 4, 5, 6]
A.L_COLORS[5] = "#134a93"
A.L_MARKERS[5] = "p"
KS = A.KS

S_MIN, F_MAX = 0.99, 0.95            # zone S: cell baseline mean >= 0.99; zone F: < 0.95; zone M: between
LO, HI = 0.3, 0.7
Q_FRAC = 0.85
MIN_ZONE = 10                        # runs needed in zone S and in zone F
L5_MIN = 6                           # runs needed per zone for the L = 5 check (T5)
T1_FRAC, T2_R, T3_FRAC, T4_RHO = 0.20, -0.3, 0.10, 0.3
T2_MIN_PAIRS = 30
MARGIN_T = 0.98                      # T6 margin rule: thoughts used iff cell baseline mean < 0.98
E_FLOOR = 1e-3                       # baseline error floor for log10(e)
SEED_T2, SEED_T4, SEED_T6 = 11, 12, 13


@contextmanager
def r2_layers():
    """analyze_r1.load / estimate_dstar and analyze.cell_tables / _heat read module-global LAYERS;
    set them to the R2 layers only for the duration of an R2 call, then restore."""
    old = (R.LAYERS, A.LAYERS)
    R.LAYERS = A.LAYERS = LAYERS
    try:
        yield
    finally:
        R.LAYERS, A.LAYERS = old


def estimate_dstar(df):
    with r2_layers():
        return R.estimate_dstar(df)


# ------------------------------------------------------------------ zones
def cell_baseline(df):
    return df[df.cond == "baseline"].groupby(["L", "kstar"]).acc.mean().rename("base_mean").reset_index()


def zone_of(b):
    return "S" if b >= S_MIN else ("F" if b < F_MAX else "M")


def label(df, base, dstar):
    lat = df[(df.cond == "latent") & df.converged].merge(base, on=["L", "kstar"], how="left")
    lat["e"] = 1 - lat.base_mean
    lat["log_e"] = np.log10(np.clip(lat.e, E_FLOOR, None))
    lat["zone"] = lat.base_mean.map(zone_of)
    lat["gap"] = lat.kstar - lat.L.map(dstar)
    return lat


# ------------------------------------------------------------------ primary: Q1, Q2, K1, K2 -> verdict
def zone_rules(lat, min_n=MIN_ZONE):
    S, F, M = lat[lat.zone == "S"], lat[lat.zone == "F"], lat[lat.zone == "M"]
    out = {"n_S": int(len(S)), "n_M": int(len(M)), "n_F": int(len(F)),
           "M_share_isr_any_gt_0.7": R._frac(M.isr_max > HI)}
    if len(S) < min_n or len(F) < min_n:
        out.update({"Q1": "not evaluable", "Q2": "not evaluable", "K1": "not evaluable", "K2": "not evaluable",
                    "verdict": "not evaluable"})
        return out
    q1, q2 = R._frac(S.isr_max < LO), R._frac(F.isr_max > HI)
    k1, k2 = R._frac(S.isr_max > HI), R._frac(F.isr_max < LO)
    out.update({"Q1_detail": q1, "Q2_detail": q2, "K1_detail": k1, "K2_detail": k2,
                "Q1": "holds" if q1["frac"] >= Q_FRAC else "fails",
                "Q2": "holds" if q2["frac"] >= Q_FRAC else "fails",
                "K1": "TRIGGERED" if k1["frac"] > 0.5 else "not triggered",
                "K2": "TRIGGERED" if k2["frac"] > 0.5 else "not triggered"})
    if "TRIGGERED" in (out["K1"], out["K2"]):
        out["verdict"] = "falsified"
    elif out["Q1"] == "holds" and out["Q2"] == "holds":
        out["verdict"] = "supported"
    else:
        out["verdict"] = "partial"
    return out


# ------------------------------------------------------------------ secondary T1-T6
def _boot_within_cells(d, stat, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(["L", "kstar"])]
    bs = []
    for _ in range(n_boot):
        s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        bs.append(stat(s))
    return np.nanpercentile(np.array(bs, float), [2.5, 97.5]).tolist()


def secondary(lat, n_boot):
    out = {}
    F = lat[lat.zone == "F"]
    # T1: first-thought bypass is common where depth fails
    if len(F) < MIN_ZONE:
        out["T1"] = {"status": "not evaluable", "n": int(len(F))}
    else:
        d = R._frac(F.isr_first < LO)
        out["T1"] = {"status": "holds" if d["frac"] >= T1_FRAC else "fails", **d}
    # T2: attention to x at the consuming position predicts bypass of that thought
    pairs = R.thought_pairs(lat)
    if len(pairs) < T2_MIN_PAIRS or pairs.attn.std() == 0 or pairs.isr.std() == 0:
        out["T2"] = {"status": "not evaluable", "n_pairs": int(len(pairs))}
    else:
        r = float(np.corrcoef(pairs.attn, pairs.isr)[0, 1])
        rng = np.random.default_rng(SEED_T2)
        by_run = {n: g for n, g in pairs.groupby("name")}
        names = list(by_run)
        bs = []
        for _ in range(n_boot):
            s = pd.concat([by_run[names[i]] for i in rng.integers(0, len(names), len(names))])
            bs.append(np.corrcoef(s.attn, s.isr)[0, 1] if s.attn.std() > 0 and s.isr.std() > 0 else np.nan)
        ci = np.nanpercentile(bs, [2.5, 97.5]).tolist()
        out["T2"] = {"status": "holds" if (r <= T2_R and ci[1] < 0) else "fails", "pearson_r": r, "ci95": ci,
                     "n_pairs": int(len(pairs)), "n_runs": len(names)}
    # T3: decodable is not used
    if len(lat) < MIN_ZONE:
        out["T3"] = {"status": "not evaluable", "n": int(len(lat))}
    else:
        d = R._frac((lat.probe_t1_hop1 > 0.8) & (lat.isr_first < 0.1))
        out["T3"] = {"status": "holds" if d["frac"] >= T3_FRAC else "fails", **d}
    # T4: share of load-bearing thoughts grows with baseline error within zone F
    if len(F) < MIN_ZONE or F.log_e.nunique() < 2:
        out["T4"] = {"status": "not evaluable", "n": int(len(F))}
    else:
        def rho(s):
            return spearmanr(s.log_e, s.frac_load_bearing).statistic if s.frac_load_bearing.nunique() > 1 else np.nan
        r = float(rho(F))
        ci = _boot_within_cells(F, rho, n_boot, SEED_T4)
        out["T4"] = {"status": "holds" if (r >= T4_RHO and ci[0] > 0) else "fails", "spearman_rho": r, "ci95": ci,
                     "n": int(len(F))}
    # T5: the zone rules on the new depth L = 5 alone
    L5 = lat[lat.L == 5]
    t5 = {}
    for z, col, op in [("S", "Q1", "<"), ("F", "Q2", ">")]:
        s = L5[L5.zone == z]
        if len(s) < L5_MIN:
            t5[col] = {"status": "not evaluable", "n": int(len(s))}
        else:
            d = R._frac(s.isr_max < LO) if op == "<" else R._frac(s.isr_max > HI)
            t5[col] = {"status": "holds" if d["frac"] >= Q_FRAC else "fails", **d}
    t5["zones_by_cell"] = {f"k{int(k)}": z for k, z in L5.groupby("kstar").zone.first().items()}
    out["T5"] = t5
    # T6: margin rule vs gap rule, run-level agreement with thought use
    if len(lat) < MIN_ZONE:
        out["T6"] = {"status": "not evaluable"}
    else:
        def agr(s):
            used = s.isr_max > HI
            return float(((s.base_mean < MARGIN_T) == used).mean()), float(((s.gap >= 0) == used).mean())
        m, g = agr(lat)
        ci = _boot_within_cells(lat, lambda s: agr(s)[0] - agr(s)[1], n_boot, SEED_T6)
        out["T6"] = {"status": "holds" if m >= g else "fails", "margin_rule_agreement": m, "gap_rule_agreement": g,
                     "difference": m - g, "difference_ci95_descriptive": ci, "n": int(len(lat))}
    return out


# ------------------------------------------------------------------ robustness / descriptive
def sensitivity(lat_base_fn):
    """Zone thresholds shifted (descriptive only)."""
    global S_MIN, F_MAX
    keep = (S_MIN, F_MAX)
    out = {}
    for s_min, f_max in [(0.98, 0.95), (0.995, 0.95), (0.99, 0.94), (0.99, 0.96)]:
        S_MIN, F_MAX = s_min, f_max
        z = zone_rules(lat_base_fn())
        out[f"S>={s_min},F<{f_max}"] = {k: z.get(k) for k in ("verdict", "Q1", "Q2", "K1", "K2", "n_S", "n_M", "n_F")}
        for q in ("Q1", "Q2"):
            if f"{q}_detail" in z:
                out[f"S>={s_min},F<{f_max}"][f"{q}_frac"] = z[f"{q}_detail"]["frac"]
    S_MIN, F_MAX = keep
    return out


def descriptive(df, lat):
    out = {}
    out["by_zone_and_L"] = {f"{z}_L{int(L)}": {"runs": int(len(s)), "share_isr_any>0.7": float((s.isr_max > HI).mean()),
                                               "share_isr_any<0.3": float((s.isr_max < LO).mean())}
                            for (z, L), s in lat.groupby(["zone", "L"])}
    out["isr_first_distribution"] = {"lt_0.1": int((lat.isr_first < 0.1).sum()), "gt_0.9": int((lat.isr_first > 0.9).sum()),
                                     "between": int(((lat.isr_first >= 0.1) & (lat.isr_first <= 0.9)).sum())}
    out["isr_any_by_seed"] = {int(s): float(g.isr_max.mean()) for s, g in lat.groupby("seed")}
    allat = df[df.cond == "latent"]
    out["latent_converged_by_L"] = {int(L): f"{int(g.converged.sum())}/{len(g)}" for L, g in allat.groupby("L")}
    out["non_converged_latent"] = allat[~allat.converged][["name", "acc", "steps", "reached_final_stage"]].to_dict("records")
    out["identity_patch_maxdiff_max"] = float(allat.identity_patch_maxdiff.max()) if len(allat) else None
    out["zone_exceptions"] = lat[((lat.zone == "S") & (lat.isr_max >= LO)) | ((lat.zone == "F") & (lat.isr_max <= HI))][
        ["name", "zone", "base_mean", "acc", "isr_max", "isr_first"]].to_dict("records")
    return out


# ------------------------------------------------------------------ figures
def fig_cells(base, lat, figdir, nseed):
    zones = {(r.L, r.kstar): zone_of(r.base_mean) for r in base.itertuples()}
    share = lat.groupby(["L", "kstar"]).isr_max.apply(lambda s: float((s > HI).mean()))
    nconv = lat.groupby(["L", "kstar"]).size()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.8))
    for ax, which in zip(axes, ["base", "share"]):
        M = np.full((len(LAYERS), len(KS)), np.nan)
        annot = [["" for _ in KS] for _ in LAYERS]
        for (L, k), z in zones.items():
            i, j = LAYERS.index(L), KS.index(k)
            if which == "base":
                v = float(base[(base.L == L) & (base.kstar == k)].base_mean.iloc[0])
                M[i, j], annot[i][j] = v, f"{v:.3f}\nzone {z}"
            elif (L, k) in share.index:
                M[i, j] = share[(L, k)]
                annot[i][j] = f"{share[(L, k)]:.2f}\n{int(nconv[(L, k)])} conv · {z}"
        A._heat(ax, M, "Baseline (T = 0): mean accuracy at k*, with zone" if which == "base" else
                "Latent: share of converged runs with ISR_any > 0.7", annot, fig=fig,
                cbar_label=f"mean over {nseed} seeds" if which == "base" else "share of runs")
        ax.set_xticklabels([f"k*={k}" for k in KS])
    fig.text(0.01, -0.05, "Zones from this round's baselines: S = mean ≥ 0.99 (predicted: thoughts bypassed), "
             "F = mean < 0.95 (predicted: thoughts used), M = between (no prediction).", color=A.INK2, fontsize=8)
    fig.savefig(os.path.join(figdir, "figR2_1_cells.png"))
    plt.close(fig)


def fig_main(lat, prior, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    rng = np.random.default_rng(6)
    for ax, (d, title) in zip(axes, [(lat, "R2 (seeds 200–205): preregistered test"),
                                     (prior, "Phase 1 + R1 (data that suggested the hypothesis)")]):
        if d is None or d.empty:
            ax.set_visible(False)
            continue
        x = np.clip(d.e, E_FLOOR, None) * np.exp(rng.uniform(-0.08, 0.08, len(d)))
        ax.axvspan(E_FLOOR * 0.8, 1 - S_MIN, color="#eef4fc", zorder=0)
        ax.axvspan(1 - F_MAX, 0.6, color="#fdf0e8", zorder=0)
        for L in LAYERS:
            s = (d.L == L).values
            if s.any():
                ax.scatter(x[s], d.isr_max[s], s=24, marker=A.L_MARKERS[L], color=A.L_COLORS[L], edgecolor=A.SURFACE,
                           linewidth=0.8, label=f"L = {L}", zorder=3)
        for t in (LO, HI):
            ax.axhline(t, color=A.GRID, linewidth=1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(E_FLOOR * 0.8, 0.6)
        ax.text(E_FLOOR * 0.9, 1.04, "zone S", color=A.INK2, fontsize=7.5)
        ax.text(1 - F_MAX + 0.003, 1.04, "zone F", color=A.INK2, fontsize=7.5)
        ax.set_xlabel("baseline error of the run's cell, 1 − mean baseline accuracy (log; ≤ 0.001 at 0.001)")
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.04, 1.09)
    axes[0].set_ylabel("ISR_any (one point per converged latent run)")
    h, lab = axes[0].get_legend_handles_labels()   # R2 has every L, including L = 5
    axes[1].legend(h, lab, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Thought use against the no-thought baseline's margin", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR2_2_isr_vs_baseline_error.png"))
    plt.close(fig)


def fig_secondary(lat, sec, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pairs = R.thought_pairs(lat)
    ax = axes[0]
    ax.scatter(pairs.attn, pairs.isr, s=16, color=A.BLUE, edgecolor=A.SURFACE, linewidth=0.6)
    t2 = sec.get("T2", {})
    if "pearson_r" in t2:
        ax.text(0.98, 0.5, f"Pearson r = {t2['pearson_r']:.2f}\n95% CI [{t2['ci95'][0]:.2f}, {t2['ci95'][1]:.2f}]\n"
                f"n = {t2['n_pairs']} pairs", transform=ax.transAxes, ha="right", va="center", fontsize=8, color=A.INK2,
                bbox=dict(facecolor=A.SURFACE, edgecolor="none", alpha=0.9), zorder=5)
    ax.set_xlabel("attention from the position holding t_j → x (mean over heads, max over layers)")
    ax.set_ylabel("ISR_j")
    ax.set_title("T2: attending to x predicts bypass of thought j", loc="left")
    ax = axes[1]
    F = lat[lat.zone == "F"]
    rng = np.random.default_rng(7)
    for L in LAYERS:
        s = F[F.L == L]
        if not s.empty:
            ax.scatter(s.e * np.exp(rng.uniform(-0.05, 0.05, len(s))), s.frac_load_bearing, s=24, marker=A.L_MARKERS[L],
                       color=A.L_COLORS[L], edgecolor=A.SURFACE, linewidth=0.8, label=f"L = {L}")
    t4 = sec.get("T4", {})
    if "spearman_rho" in t4:
        ax.text(0.02, 0.94, f"Spearman ρ = {t4['spearman_rho']:.2f} [{t4['ci95'][0]:.2f}, {t4['ci95'][1]:.2f}]",
                transform=ax.transAxes, fontsize=8, color=A.INK2,
                bbox=dict(facecolor=A.SURFACE, edgecolor="none", alpha=0.9), zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("baseline error of the run's cell (zone F runs)")
    ax.set_ylabel("share of thoughts with ISR_j > 0.5")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("T4: more of the chain is used as the baseline fails harder", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for a_ in axes:
        a_.grid(color=A.GRID, linewidth=0.6)
        a_.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR2_3_secondary.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def evaluate(df, n_boot):
    base = cell_baseline(df)
    dstar = estimate_dstar(df)
    lat = label(df, base, dstar)
    return {"Dstar": dstar, "primary": zone_rules(lat), "secondary": secondary(lat, n_boot)}, lat, base


def prior_runs(paths):
    parts = []
    for p in paths:
        if os.path.exists(p):
            d = pd.read_csv(p)
            d = d[d.L.isin(LAYERS)]
            b = cell_baseline(d)
            lat = d[(d.cond == "latent") & d.converged].merge(b, on=["L", "kstar"])
            lat["e"] = 1 - lat.base_mean
            parts.append(lat)
    return pd.concat(parts) if parts else None


def main():
    with r2_layers():
        _main()


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "results_r2", "runs"))
    p.add_argument("--out", default=os.path.join(ROOT, "results_r2"))
    p.add_argument("--prior", nargs="*", default=[os.path.join(ROOT, "results", "summary.csv"),
                                                  os.path.join(ROOT, "results_r1", "summary.csv")])
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    df, raw = R.load(a.runs)
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    res, lat, base = evaluate(df, a.boot)
    base.assign(zone=base.base_mean.map(zone_of)).to_csv(os.path.join(a.out, "cells.csv"), index=False)
    res["sensitivity_zone_thresholds"] = sensitivity(lambda: label(df, base, res["Dstar"]))
    # robustness: zones from baselines pooled over all rounds (cells with prior baselines; L = 5 from R2 only)
    pooled = [df[df.cond == "baseline"]]
    for pth in a.prior:
        if os.path.exists(pth):
            d = pd.read_csv(pth)
            pooled.append(d[(d.cond == "baseline") & d.L.isin(LAYERS)])
    pb = cell_baseline(pd.concat(pooled))
    res["robustness_pooled_baselines"] = zone_rules(label(df, pb, res["Dstar"]))
    # the PREREG_R1 (gap-based H1') rules on R2 data
    r1res, _ = R.evaluate(df, a.boot)
    res["PREREG_R1_rules_on_R2"] = {"Dstar": r1res["Dstar"], "primary": r1res["primary"],
                                    "R3": {k: v for k, v in r1res["R3"].items() if k != "_boot"},
                                    "secondary": r1res["secondary"]}
    res["descriptive"] = descriptive(df, lat)
    res["n_runs"] = {c: int((df.cond == c).sum()) for c in ("baseline", "latent")}
    res["seeds"] = sorted(int(s) for s in df.seed.unique())

    fig_cells(base, lat, figdir, df.seed.nunique())
    fig_main(lat, prior_runs(a.prior), figdir)
    fig_secondary(lat, res["secondary"], figdir)

    out = R.strip(res)
    json.dump(out, open(os.path.join(a.out, "analysis_r2.json"), "w"), indent=1, default=float)
    pr = out["primary"]
    md = [f"# R2 analysis (auto-generated)\n\nRuns: {out['n_runs']}, seeds {out['seeds']}\n",
          "## Verdict (H2, three-zone margin hypothesis)\n",
          f"**{pr['verdict']}** — Q1 {pr['Q1']}, Q2 {pr['Q2']}, K1 {pr['K1']}, K2 {pr['K2']}\n",
          "```\n" + json.dumps({k: out[k] for k in ("primary", "secondary")}, indent=1, default=float) + "\n```\n",
          "## Robustness and sensitivity\n",
          "```\n" + json.dumps({k: out[k] for k in ("robustness_pooled_baselines", "sensitivity_zone_thresholds")},
                              indent=1, default=float) + "\n```\n",
          "## PREREG_R1 rules (gap-based H1') on R2 data\n",
          "```\n" + json.dumps(out["PREREG_R1_rules_on_R2"], indent=1, default=float) + "\n```\n",
          "## Descriptive\n", "```\n" + json.dumps(out["descriptive"], indent=1, default=float) + "\n```\n",
          "## Cells\n", A.md_table(base.assign(zone=base.base_mean.map(zone_of)), ["L", "kstar", "base_mean", "zone"]),
          "\n## All latent runs\n",
          A.md_table(df[df.cond == "latent"].merge(base, on=["L", "kstar"]),
                     ["name", "base_mean", "acc", "converged", "steps", "isr_first", "isr_max", "n_load_bearing"]),
          "\n## All baseline runs\n", A.md_table(df[df.cond == "baseline"], ["name", "acc", "chance", "steps"])]
    open(os.path.join(a.out, "analysis_r2.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]))


if __name__ == "__main__":
    main()
