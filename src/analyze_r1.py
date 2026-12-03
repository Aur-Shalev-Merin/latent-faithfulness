"""Replication R1 analysis. Decision rules follow PREREG_R1.md exactly.

Reads results_r1/runs/*.json and writes results_r1/{summary.csv, cells.csv,
analysis_r1.json, analysis_r1.md, figures/*.png}.

Usage: python src/analyze_r1.py [--runs results_r1/runs] [--out results_r1] [--boot 2000]
                                [--phase1 results/summary.csv]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402  (loading, 4-parameter fit, palette)

plt = A.plt
ROOT = A.ROOT
LAYERS = [2, 3, 4, 6]
KS = A.KS
CONV = A.CONV                       # 0.95: convergence and D* threshold
LO, HI = A.THR_LO, A.THR_HI         # 0.3, 0.7
SHARP_B = A.SHARP_B                 # 2 ln(7/3) = 1.695
MIN_GROUP = 10                      # runs needed on each side for R1/R2/G1/G2/S1/S4
R1_FRAC, R2_FRAC = 0.90, 0.80
RISE_MIN, M_CI_LO, M_CI_HI = 0.6, -1.0, 0.0   # gap is integer: midpoint in [-1, 0] <=> boundary between gap -1 and 0
S1_FRAC, S2_R, S3_FRAC, S4_RHO = 0.20, -0.3, 0.10, 0.3
S2_MIN_PAIRS = 30
PHASE1_DSTAR = {2: 2, 3: 3, 4: 4, 6: 4}
SEED_PRIMARY, SEED_S2, SEED_S4 = 0, 1, 2

A.LAYERS = LAYERS                   # analyze.cell_tables / _heat read this module global


# ------------------------------------------------------------------ loading
def load(run_dir):
    df, raw = A.load_runs(run_dir)
    df = df[df.L.isin(LAYERS)].copy()
    raw = {k: v for k, v in raw.items() if v["config"]["L"] in LAYERS}
    # attention to x from the position that holds t_j (and computes t_{j+1}), mean over heads, max over layers
    extra = {}
    for name, r in raw.items():
        if r["config"]["cond"] != "latent":
            continue
        att, k = r["attn_to_x"], r["config"]["kstar"]
        nl = len(att)
        extra[name] = {f"attn_x_t{j}_maxL": max(att[str(l)][f"t{j}"] for l in range(1, nl + 1)) for j in range(1, k)}
    if extra:
        df = df.merge(pd.DataFrame.from_dict(extra, orient="index").rename_axis("name").reset_index(), on="name", how="left")
    if "isr_max" in df:
        df["frac_load_bearing"] = df.n_load_bearing / df.kstar
    return df.sort_values(["cond", "L", "kstar", "seed"]).reset_index(drop=True), raw


def estimate_dstar(df):
    """PREREG_R1 §3: D*(L) = largest k* whose baseline accuracy, averaged over all seeds, is >= 0.95 (0 if none)."""
    base = df[df.cond == "baseline"].groupby(["L", "kstar"]).acc.mean().reset_index()
    return {L: int(max(base[(base.L == L) & (base.acc >= CONV)].kstar, default=0)) for L in LAYERS}


def converged_latent(df, dstar):
    lat = df[(df.cond == "latent") & df.converged].copy()
    lat["gap"] = lat.kstar - lat.L.map(dstar)
    return lat


def wilson(h, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = h / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - w, c + w]


def _frac(mask):
    h, n = int(mask.sum()), int(len(mask))
    return {"n": n, "hits": h, "frac": (h / n if n else float("nan")), "wilson95": wilson(h, n)}


# ------------------------------------------------------------------ primary: R1, R2, G1, G2 -> verdict
def primary(lat):
    lo, hi = lat[lat.gap <= -1], lat[lat.gap >= 0]
    out = {"n_gap_le_-1": int(len(lo)), "n_gap_ge_0": int(len(hi))}
    if len(lo) < MIN_GROUP or len(hi) < MIN_GROUP:
        out.update({"R1": "not evaluable", "R2": "not evaluable", "G1": "not evaluable", "G2": "not evaluable",
                    "verdict": "not evaluable"})
        return out
    r1, r2 = _frac(hi.isr_max > HI), _frac(lo.isr_max < LO)
    g1, g2 = _frac(lo.isr_max > HI), _frac(hi.isr_max < LO)
    out["R1_detail"], out["R2_detail"], out["G1_detail"], out["G2_detail"] = r1, r2, g1, g2
    out["R1"] = "holds" if r1["frac"] >= R1_FRAC else "fails"
    out["R2"] = "holds" if r2["frac"] >= R2_FRAC else "fails"
    out["G1"] = "TRIGGERED" if g1["frac"] > 0.5 else "not triggered"
    out["G2"] = "TRIGGERED" if g2["frac"] > 0.5 else "not triggered"
    if "TRIGGERED" in (out["G1"], out["G2"]):
        out["verdict"] = "falsified"
    elif out["R1"] == "holds" and out["R2"] == "holds":
        out["verdict"] = "replicates"
    else:
        out["verdict"] = "partial"
    return out


# ------------------------------------------------------------------ R3: shape of the boundary (4-parameter logistic)
def shape(lat, n_boot, col="isr_max", seed=SEED_PRIMARY):
    if lat.empty or lat.gap.nunique() < 2 or (lat.gap <= -1).sum() == 0 or (lat.gap >= 0).sum() == 0:
        return {"status": "not evaluable", "n_runs": int(len(lat))}
    f4 = A.fit_logistic4(lat.gap, lat[col])
    rng = np.random.default_rng(seed)
    groups = [g for _, g in lat.groupby(["L", "kstar"])]
    boots = []
    for _ in range(n_boot):
        s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        q = A.fit_logistic4(s.gap, s[col])
        boots.append([q["lo"], q["hi"], q["b"], q["m"]])
    boots = np.array(boots)
    b_ci = np.percentile(boots[:, 2], [2.5, 97.5]).tolist()
    m_ci = np.percentile(boots[:, 3], [2.5, 97.5]).tolist()
    rise = f4["hi"] - f4["lo"]
    ok = rise >= RISE_MIN and b_ci[0] >= SHARP_B and m_ci[0] >= M_CI_LO and m_ci[1] <= M_CI_HI
    return {"status": "holds" if ok else "fails", "n_runs": int(len(lat)), "n_boot": n_boot, **f4, "rise": rise,
            "rise_ci95": np.percentile(boots[:, 1] - boots[:, 0], [2.5, 97.5]).tolist(),
            "b_ci95": b_ci, "m_ci95": m_ci,
            "frac_boot_b_at_bound": float(np.mean(boots[:, 2] >= A.B_BOUND - 1e-3)),
            "checks": {"rise>=0.6": bool(rise >= RISE_MIN), "b_ci_lo>=1.695": bool(b_ci[0] >= SHARP_B),
                       "m_ci_within[-1,0]": bool(m_ci[0] >= M_CI_LO and m_ci[1] <= M_CI_HI)},
            "_boot": boots}


# ------------------------------------------------------------------ secondary predictions S1-S4
def thought_pairs(lat):
    rows = []
    for r in lat.itertuples():
        for j in range(1, int(r.kstar)):
            rows.append({"name": r.name, "j": j, "gap": r.gap, "attn": getattr(r, f"attn_x_t{j}_maxL"),
                         "isr": getattr(r, f"isr_j{j}")})
    return pd.DataFrame(rows, columns=["name", "j", "gap", "attn", "isr"])


def secondary(lat, n_boot):
    out = {}
    # S1: first-thought bypass is common even when thoughts are needed
    hi1 = lat[lat.gap >= 1]
    if len(hi1) < MIN_GROUP:
        out["S1"] = {"status": "not evaluable", "n": int(len(hi1))}
    else:
        d = _frac(hi1.isr_first < LO)
        out["S1"] = {"status": "holds" if d["frac"] >= S1_FRAC else "fails", **d}
    # S2: attention to x at the consuming position predicts bypass of that thought
    pairs = thought_pairs(lat)
    if len(pairs) < S2_MIN_PAIRS or pairs.attn.std() == 0 or pairs.isr.std() == 0:
        out["S2"] = {"status": "not evaluable", "n_pairs": int(len(pairs))}
    else:
        r = float(np.corrcoef(pairs.attn, pairs.isr)[0, 1])
        rng = np.random.default_rng(SEED_S2)
        by_run = {n: g for n, g in pairs.groupby("name")}
        names = list(by_run)
        bs = []
        for _ in range(n_boot):
            s = pd.concat([by_run[names[i]] for i in rng.integers(0, len(names), len(names))])
            bs.append(np.corrcoef(s.attn, s.isr)[0, 1] if s.attn.std() > 0 and s.isr.std() > 0 else np.nan)
        ci = np.nanpercentile(bs, [2.5, 97.5]).tolist()
        out["S2"] = {"status": "holds" if (r <= S2_R and ci[1] < 0) else "fails", "pearson_r": r, "ci95": ci,
                     "n_pairs": int(len(pairs)), "n_runs": len(names)}
    # S3: decodable is not used
    if len(lat) < MIN_GROUP:
        out["S3"] = {"status": "not evaluable", "n": int(len(lat))}
    else:
        d = _frac((lat.probe_t1_hop1 > 0.8) & (lat.isr_first < 0.1))
        out["S3"] = {"status": "holds" if d["frac"] >= S3_FRAC else "fails", **d}
    # S4: share of load-bearing thoughts grows with gap beyond capacity
    hi = lat[lat.gap >= 0]
    if len(hi) < MIN_GROUP or hi.gap.nunique() < 2:
        out["S4"] = {"status": "not evaluable", "n": int(len(hi))}
    else:
        rho = float(spearmanr(hi.gap, hi.frac_load_bearing).statistic)
        rng = np.random.default_rng(SEED_S4)
        groups = [g for _, g in hi.groupby(["L", "kstar"])]
        bs = []
        for _ in range(n_boot):
            s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
            bs.append(spearmanr(s.gap, s.frac_load_bearing).statistic if s.frac_load_bearing.nunique() > 1 else np.nan)
        ci = np.nanpercentile(bs, [2.5, 97.5]).tolist()
        out["S4"] = {"status": "holds" if (rho >= S4_RHO and ci[0] > 0) else "fails", "spearman_rho": rho, "ci95": ci,
                     "n": int(len(hi)),
                     "count_spearman_rho_descriptive": float(spearmanr(hi.gap, hi.n_load_bearing).statistic)}
    return out


# ------------------------------------------------------------------ the original Phase 1 rules on R1 data (secondary)
def original_h1(df, dstar):
    cells, _, _ = A.cell_tables(df)
    cells["gap"] = cells.kstar - cells.L.map(dstar)
    nseeds = df[df.cond == "latent"].groupby(["L", "kstar"]).seed.nunique()
    need = cells.apply(lambda r: math.ceil(2 * nseeds.get((r.L, r.kstar), 3) / 3), axis=1)
    cells["eligible"] = cells.n_converged.fillna(0) >= need     # 2/3 of seeds, as in PREREG.md B (4 of 6 here)
    return cells, A.decide(cells)


# ------------------------------------------------------------------ descriptive / exploratory
def descriptive(df, lat, dstar):
    out = {}
    out["by_gap"] = {int(g): {"runs": int(len(s)), "mean_isr_any": float(s.isr_max.mean()),
                              "frac_isr_any>0.7": float((s.isr_max > HI).mean()),
                              "frac_isr_any<0.3": float((s.isr_max < LO).mean()),
                              "mean_isr_first": float(s.isr_first.mean()),
                              "frac_isr_first<0.3": float((s.isr_first < LO).mean()),
                              "mean_n_load_bearing": float(s.n_load_bearing.mean()),
                              "mean_frac_load_bearing": float(s.frac_load_bearing.mean())}
                     for g, s in lat.groupby("gap")}
    v = lat.isr_first
    out["isr_first_distribution"] = {"n": int(len(v)), "lt_0.1": int((v < 0.1).sum()), "gt_0.9": int((v > 0.9).sum()),
                                     "between": int(((v >= 0.1) & (v <= 0.9)).sum())}
    out["isr_first_by_seed"] = {int(s): float(g.isr_first.mean()) for s, g in lat.groupby("seed")}
    out["isr_any_by_seed"] = {int(s): float(g.isr_max.mean()) for s, g in lat.groupby("seed")}
    allat = df[df.cond == "latent"]
    out["latent_converged_by_L"] = {int(L): f"{int(g.converged.sum())}/{len(g)}" for L, g in allat.groupby("L")}
    out["non_converged_latent"] = allat[~allat.converged][["name", "acc", "steps", "reached_final_stage"]].to_dict("records")
    out["identity_patch_maxdiff_max"] = float(allat.identity_patch_maxdiff.max()) if len(allat) else None
    pairs = thought_pairs(lat)
    out["per_thought_isr_by_j_gap_ge_0"] = {int(j): float(g.isr.mean()) for j, g in pairs[pairs.gap >= 0].groupby("j")}
    return out


# ------------------------------------------------------------------ figures
def fig_accuracy(cells, dstar, figdir, nseed):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.2))
    for ax, (col, mn, mx, title) in zip(axes, [("base_acc_mean", "base_acc_min", "base_acc_max", "Baseline (T = 0): accuracy at k*"),
                                               ("lat_acc_mean", "lat_acc_min", "lat_acc_max", "Latent (T = k): accuracy at k*")]):
        M = np.full((len(LAYERS), len(KS)), np.nan)
        annot = [["" for _ in KS] for _ in LAYERS]
        for r in cells.itertuples():
            i, j = LAYERS.index(r.L), KS.index(r.kstar)
            v = getattr(r, col)
            if pd.isna(v):
                continue
            M[i, j] = v
            annot[i][j] = f"{v:.2f}\n[{getattr(r, mn):.2f}–{getattr(r, mx):.2f}]"
        A._heat(ax, M, title, annot, fig=fig, cbar_label=f"accuracy (mean over {nseed} seeds)")
        ax.set_xticklabels([f"k*={k}" for k in KS])
        for i, L in enumerate(LAYERS):
            for j in range(len(KS)):
                if M[i, j] >= CONV:
                    ax.add_patch(A.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=A.INK, linewidth=1.2))
            x = dstar[L] - 0.5
            ax.plot([x, x], [i - 0.5, i + 0.5], color=A.ORANGE, linewidth=2.5, solid_capstyle="butt")
        ax.set_xlim(-0.5, len(KS) - 0.5)
    fig.text(0.01, -0.07, "Mean [min–max] over seeds. Outlined: mean ≥ 0.95. Orange line: D*(L) re-estimated from these baselines "
             "(cells right of it have gap ≥ 1).", color=A.INK2, fontsize=8)
    fig.savefig(os.path.join(figdir, "figR1_1_accuracy.png"))
    plt.close(fig)


def fig_main(lat, sh, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    rng = np.random.default_rng(3)
    for ax, col, title in [(axes[0], "isr_max", "ISR_any = max_j ISR_j (primary)"),
                           (axes[1], "isr_first", "ISR_first = ISR_1 (Phase 1 metric; S1)")]:
        for L in LAYERS:
            s = lat[lat.L == L]
            if s.empty:
                continue
            ax.scatter(s.gap + rng.uniform(-0.18, 0.18, len(s)), s[col], s=26, marker=A.L_MARKERS[L],
                       color=A.L_COLORS[L], edgecolor=A.SURFACE, linewidth=0.9, label=f"L = {L}", zorder=3)
        for t in (LO, HI):
            ax.axhline(t, color=A.GRID, linewidth=1, zorder=0)
        ax.axvline(-0.5, color=A.ORANGE, linewidth=1.5, zorder=0)
        ax.set_xlabel("gap = k* − D*(L)")
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.04, 1.08)
    if sh.get("status") in ("holds", "fails") and not lat.empty:
        gx = np.linspace(lat.gap.min() - 0.5, lat.gap.max() + 0.5, 300)
        b4 = sh["_boot"]
        curves = b4[:, :1] + (b4[:, 1:2] - b4[:, :1]) / (1 + np.exp(-b4[:, 2:3] * (gx[None] - b4[:, 3:4])))
        lo_, hi_ = np.percentile(curves, [2.5, 97.5], axis=0)
        axes[0].fill_between(gx, lo_, hi_, color=A.NEUTRAL, alpha=0.25, linewidth=0, zorder=1)
        axes[0].plot(gx, sh["lo"] + (sh["hi"] - sh["lo"]) / (1 + np.exp(-sh["b"] * (gx - sh["m"]))), color=A.INK,
                     linewidth=1.8, zorder=2, label=f"4-param fit: midpoint {sh['m']:.2f}, b {sh['b']:.1f}")
    axes[0].text(-0.45, 1.04, "predicted boundary (between gap −1 and 0)", color=A.INK2, fontsize=7.5)
    axes[0].set_ylabel("ISR (one point per converged latent run)")
    h, lab = axes[0].get_legend_handles_labels()
    fit = [i for i, l in enumerate(lab) if l.startswith("4-param")]
    axes[0].legend([h[i] for i in fit], [lab[i] for i in fit], frameon=False, fontsize=7.5, loc="upper left",
                   bbox_to_anchor=(0.0, 0.93))
    axes[1].legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=8, loc="center left",
                   bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Replication R1: interchange success against gap", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR1_2_isr_vs_gap.png"))
    plt.close(fig)


def fig_secondary(lat, sec, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pairs = thought_pairs(lat)
    ax = axes[0]
    for m, colr, lab, mk in [(pairs.gap <= -1, A.ORANGE, "gap ≤ −1", "s"), (pairs.gap >= 0, A.BLUE, "gap ≥ 0", "o")]:
        ax.scatter(pairs.attn[m], pairs.isr[m], s=18, color=colr, marker=mk, edgecolor=A.SURFACE, linewidth=0.7, label=lab)
    s2 = sec.get("S2", {})
    if "pearson_r" in s2:
        ax.text(0.98, 0.5, f"Pearson r = {s2['pearson_r']:.2f}\n95% CI [{s2['ci95'][0]:.2f}, {s2['ci95'][1]:.2f}]\n"
                f"n = {s2['n_pairs']} (run, j < k*) pairs", transform=ax.transAxes, ha="right", va="center", fontsize=8,
                color=A.INK2)
    ax.set_xlabel("attention from the position holding t_j → x\n(mean over heads, max over layers)")
    ax.set_ylabel("ISR_j")
    ax.set_title("S2: attending to x predicts bypass of thought j", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1]
    hi = lat[lat.gap >= 0]
    rng = np.random.default_rng(4)
    for L in LAYERS:
        s = hi[hi.L == L]
        if s.empty:
            continue
        ax.scatter(s.gap + rng.uniform(-0.18, 0.18, len(s)), s.frac_load_bearing, s=26, marker=A.L_MARKERS[L],
                   color=A.L_COLORS[L], edgecolor=A.SURFACE, linewidth=0.9, label=f"L = {L}")
    if len(hi):
        mg = hi.groupby("gap").frac_load_bearing.mean()
        ax.plot(mg.index, mg.values, color=A.INK, linewidth=1.5, label="mean")
    s4 = sec.get("S4", {})
    if "spearman_rho" in s4:
        ax.text(0.98, 0.06, f"Spearman ρ = {s4['spearman_rho']:.2f} [{s4['ci95'][0]:.2f}, {s4['ci95'][1]:.2f}]",
                transform=ax.transAxes, ha="right", fontsize=8, color=A.INK2)
    ax.set_xlabel("gap = k* − D*(L)  (gap ≥ 0 runs)")
    ax.set_ylabel("share of thoughts with ISR_j > 0.5")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("S4: more of the chain is used as gap grows", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for a_ in axes:
        a_.grid(color=A.GRID, linewidth=0.6)
        a_.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR1_3_secondary.png"))
    plt.close(fig)


def fig_phase_compare(lat, p1_lat, figdir):
    if p1_lat is None or p1_lat.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, (col, op, thr, title) in zip(axes, [("isr_max", ">", HI, "share of runs with ISR_any > 0.7"),
                                                ("isr_first", "<", LO, "share of runs with ISR_first < 0.3")]):
        for d, colr, lab, off in [(p1_lat, A.NEUTRAL, "Phase 1 (seeds 0–2, L ≥ 2)", -0.12), (lat, A.BLUE, "R1 (seeds 100–105)", 0.12)]:
            xs, ys, los, his = [], [], [], []
            for g, s in d.groupby("gap"):
                m = (s[col] > thr) if op == ">" else (s[col] < thr)
                h, n = int(m.sum()), len(s)
                ci = wilson(h, n)
                xs.append(g + off); ys.append(h / n); los.append(max(0.0, h / n - ci[0])); his.append(max(0.0, ci[1] - h / n))
            ax.errorbar(xs, ys, yerr=[los, his], fmt="o", color=colr, ecolor=colr, elinewidth=1, capsize=2, markersize=5,
                        label=lab)
        ax.axvline(-0.5, color=A.ORANGE, linewidth=1.5, zorder=0)
        ax.set_xlabel("gap = k* − D*(L) (each phase's own D*)")
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.04, 1.06)
        ax.grid(color=A.GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("share of converged runs (Wilson 95% CI)")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR1_4_phase1_vs_r1.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def evaluate(df, n_boot, dstar=None):
    """All preregistered R1 decisions for one run table. dstar=None -> re-estimate (primary)."""
    dstar = dstar or estimate_dstar(df)
    lat = converged_latent(df, dstar)
    pr = primary(lat)
    sh = shape(lat, n_boot)
    sec = secondary(lat, n_boot)
    return {"Dstar": dstar, "primary": pr, "R3": sh, "secondary": sec}, lat


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "results_r1", "runs"))
    p.add_argument("--out", default=os.path.join(ROOT, "results_r1"))
    p.add_argument("--phase1", default=os.path.join(ROOT, "results", "summary.csv"))
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    df, raw = load(a.runs)
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    nseed = df.seed.nunique()

    res, lat = evaluate(df, a.boot)
    dstar = res["Dstar"]
    cells, h1 = original_h1(df, dstar)
    cells.to_csv(os.path.join(a.out, "cells.csv"), index=False)
    res["original_H1_rules"] = h1
    rob, _ = evaluate(df, a.boot, dstar=PHASE1_DSTAR)
    res["robustness_phase1_Dstar"] = {"Dstar": PHASE1_DSTAR, "primary": rob["primary"],
                                      "R3": {k: v for k, v in rob["R3"].items() if k != "_boot"}}
    res["descriptive"] = descriptive(df, lat, dstar)
    res["n_runs"] = {c: int((df.cond == c).sum()) for c in ("baseline", "latent")}
    res["seeds"] = sorted(int(s) for s in df.seed.unique())

    p1_lat = None
    if os.path.exists(a.phase1):
        p1 = pd.read_csv(a.phase1)
        p1 = p1[p1.L.isin(LAYERS) & (p1.cond == "latent") & p1.converged].copy()
        p1["gap"] = p1.kstar - p1.L.map(PHASE1_DSTAR)
        p1_lat = p1
    fig_accuracy(cells, dstar, figdir, nseed)
    fig_main(lat, res["R3"], figdir)
    fig_secondary(lat, res["secondary"], figdir)
    fig_phase_compare(lat, p1_lat, figdir)

    out = strip(res)
    json.dump(out, open(os.path.join(a.out, "analysis_r1.json"), "w"), indent=1, default=float)
    md = [f"# R1 analysis (auto-generated)\n\nRuns: {out['n_runs']}, seeds {out['seeds']}\n",
          f"D*(L) re-estimated: {dstar}\n", "## Verdict\n",
          f"**{out['primary']['verdict']}** — R1 {out['primary']['R1']}, R2 {out['primary']['R2']}, "
          f"G1 {out['primary']['G1']}, G2 {out['primary']['G2']}; R3 (sharp boundary) {out['R3']['status']}\n",
          "```\n" + json.dumps({k: out[k] for k in ("primary", "R3", "secondary")}, indent=1, default=float) + "\n```\n",
          "## Original Phase 1 rules (PREREG.md B) on R1 data\n",
          "```\n" + json.dumps(out["original_H1_rules"], indent=1, default=float) + "\n```\n",
          "## Robustness: Phase 1 D*\n",
          "```\n" + json.dumps(out["robustness_phase1_Dstar"], indent=1, default=float) + "\n```\n",
          "## Descriptive\n", "```\n" + json.dumps(out["descriptive"], indent=1, default=float) + "\n```\n",
          "## Cells\n",
          A.md_table(cells, [c for c in ["L", "kstar", "gap", "base_acc_mean", "base_acc_min", "base_acc_max", "lat_acc_mean",
                                         "n_converged", "eligible", "isr_first_cell", "isr_mean_cell"] if c in cells]),
          "\n## All latent runs\n",
          A.md_table(lat if lat.empty else df[df.cond == "latent"].assign(gap=lambda d: d.kstar - d.L.map(dstar)),
                     ["name", "gap", "acc", "converged", "steps", "isr_first", "isr_max", "n_load_bearing"]),
          "\n## All baseline runs\n", A.md_table(df[df.cond == "baseline"], ["name", "acc", "chance", "steps"])]
    open(os.path.join(a.out, "analysis_r1.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:5]))


if __name__ == "__main__":
    main()
