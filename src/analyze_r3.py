"""Round R3 analysis. Decision rules follow PREREG_R3.md exactly.

Reads results_r3/runs/*.json and writes results_r3/{summary.csv, cells.csv,
analysis_r3.json, analysis_r3.md, figures/*.png}.

Usage: python src/analyze_r3.py [--runs results_r3/runs] [--out results_r3] [--boot 2000]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import analyze_r1 as R  # noqa: E402
import analyze_r2 as Q  # noqa: E402

plt = A.plt
ROOT = A.ROOT
LAYERS = Q.LAYERS                                    # 2, 3, 4, 5, 6
CELLS = [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3), (6, 1), (6, 2), (6, 3), (6, 4)]

P_MIN, N_MIN = 0.999, 0.99           # zone P: b >= 0.999; zone N: 0.99 <= b < 0.999; zone B: b < 0.99
LO, HI = 0.3, 0.7
A1_FRAC = 0.95                       # A1: share of zone-P runs with ISR_any < 0.3
A2_MIN_SHARE, A2_ALPHA = 0.10, 0.05  # A2: zone-N share with ISR_any > 0.7, and one-sided Fisher p
KA_FRAC = 0.10                       # KA: zone-P share with ISR_any > 0.7 above this falsifies
MIN_P, MIN_N = 30, 15                # converged runs needed in zone P and zone N
U2_R, U2_MIN_CELLS = 0.5, 8
U3_ALPHA, U3_MIN_RUNS = 0.05, 20
E_FLOOR = 1e-4
F4 = {"base_mean": "{:.4f}", "base_sd": "{:.4f}", "base_min": "{:.4f}", "acc": "{:.4f}"}
SEED_CLUSTER = 21
PRIOR = [os.path.join(ROOT, "results", "summary.csv"), os.path.join(ROOT, "results_r1", "summary.csv"),
         os.path.join(ROOT, "results_r2", "summary.csv")]


def in_cells(df):
    return df[[(int(L), int(k)) in CELLS for L, k in zip(df.L, df.kstar)]].copy()


def cell_baseline(df):
    g = df[df.cond == "baseline"].groupby(["L", "kstar"]).acc
    return pd.concat([g.mean().rename("base_mean"), g.std().rename("base_sd"), g.min().rename("base_min"),
                      g.size().rename("n_base")], axis=1).reset_index()


def zone_of(b):
    return "P" if b >= P_MIN else ("N" if b >= N_MIN else "B")


def label(df, base):
    lat = df[(df.cond == "latent") & df.converged].merge(base[["L", "kstar", "base_mean"]], on=["L", "kstar"], how="left")
    lat["e"] = 1 - lat.base_mean
    lat["zone"] = lat.base_mean.map(zone_of)
    return lat


# ------------------------------------------------------------------ primary: A1, A2, KA, KB -> verdict
def primary(lat):
    P, N = lat[lat.zone == "P"], lat[lat.zone == "N"]
    out = {"n_P": int(len(P)), "n_N": int(len(N)), "n_B": int((lat.zone == "B").sum())}
    if len(P) < MIN_P or len(N) < MIN_N:
        out.update({k: "not evaluable" for k in ("A1", "A2", "KA", "KB", "verdict")})
        return out
    a1 = R._frac(P.isr_max < LO)
    uP, uN = R._frac(P.isr_max > HI), R._frac(N.isr_max > HI)
    table = [[uN["hits"], uN["n"] - uN["hits"]], [uP["hits"], uP["n"] - uP["hits"]]]
    p = float(fisher_exact(table, alternative="greater").pvalue)
    out.update({"A1_detail": a1, "P_used": uP, "N_used": uN, "fisher_one_sided_p": p,
                "A1": "holds" if a1["frac"] >= A1_FRAC else "fails",
                "A2": "holds" if (uN["frac"] >= A2_MIN_SHARE and p < A2_ALPHA) else "fails",
                "KA": "TRIGGERED" if uP["frac"] > KA_FRAC else "not triggered",
                "KB": "TRIGGERED" if uN["frac"] <= uP["frac"] else "not triggered"})
    if "TRIGGERED" in (out["KA"], out["KB"]):
        out["verdict"] = "falsified"
    elif out["A1"] == "holds" and out["A2"] == "holds":
        out["verdict"] = "supported"
    else:
        out["verdict"] = "partial"
    return out


def cluster_bootstrap(lat, n_boot, seed=SEED_CLUSTER):
    """Descriptive: N-minus-P difference in share with ISR_any > 0.7, resampling whole cells within each zone."""
    P, N = lat[lat.zone == "P"], lat[lat.zone == "N"]
    if P.empty or N.empty:
        return None
    cp = [g.isr_max.values for _, g in P.groupby(["L", "kstar"])]
    cn = [g.isr_max.values for _, g in N.groupby(["L", "kstar"])]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        sp = np.concatenate([cp[i] for i in rng.integers(0, len(cp), len(cp))])
        sn = np.concatenate([cn[i] for i in rng.integers(0, len(cn), len(cn))])
        bs.append((sn > HI).mean() - (sp > HI).mean())
    diff = float((N.isr_max > HI).mean() - (P.isr_max > HI).mean())
    return {"difference": diff, "ci95": np.percentile(bs, [2.5, 97.5]).tolist(), "n_cells_P": len(cp),
            "n_cells_N": len(cn)}


# ------------------------------------------------------------------ secondary U1-U3
def cell_shares(lat):
    g = lat.groupby(["L", "kstar"]).isr_max
    return pd.concat([g.apply(lambda s: float((s > HI).mean())).rename("share_used"), g.size().rename("n_conv")],
                     axis=1).reset_index()


def secondary(df, lat, prior):
    out = {}
    # U1: PREREG_R2's Q1 and K1 on zone S = P + N (b >= 0.99)
    S = lat[lat.base_mean >= N_MIN]
    if len(S) < Q.MIN_ZONE:
        out["U1"] = {"status": "not evaluable", "n": int(len(S))}
    else:
        q1, k1 = R._frac(S.isr_max < LO), R._frac(S.isr_max > HI)
        out["U1"] = {"status": "holds" if q1["frac"] >= Q.Q_FRAC else "fails",
                     "K1": "TRIGGERED" if k1["frac"] > 0.5 else "not triggered", "Q1_detail": q1, "K1_detail": k1}
    # U2: cell-level reproducibility against the pooled earlier rounds
    if prior is None or prior.empty:
        out["U2"] = {"status": "not evaluable", "reason": "no earlier rounds"}
    else:
        m = cell_shares(lat).merge(cell_shares(prior), on=["L", "kstar"], suffixes=("", "_prior"))
        if len(m) < U2_MIN_CELLS or m.share_used.std() == 0 or m.share_used_prior.std() == 0:
            out["U2"] = {"status": "not evaluable", "n_cells": int(len(m))}
        else:
            r = float(pearsonr(m.share_used, m.share_used_prior)[0])
            out["U2"] = {"status": "holds" if r >= U2_R else "fails", "pearson_r": r, "n_cells": int(len(m)),
                         "cells": m.round(4).to_dict("records")}
    # U3: the paired twin baseline (same eff_seed: same init and data stream) within mixed cells
    w = twin_table(df, lat)
    if len(w) < U3_MIN_RUNS or w.twin_c.std() == 0:
        out["U3"] = {"status": "not evaluable", "n_runs": int(len(w))}
    else:
        sp = spearmanr(w.twin_c, w.isr_max, alternative="greater")
        out["U3"] = {"status": "holds" if (sp.statistic > 0 and sp.pvalue < U3_ALPHA) else "fails",
                     "spearman_rho": float(sp.statistic), "p_one_sided": float(sp.pvalue), "n_runs": int(len(w)),
                     "mixed_cells": sorted({f"L{int(L)}k{int(k)}" for L, k in zip(w.L, w.kstar)})}
    return out


def twin_table(df, lat):
    b = df[df.cond == "baseline"][["L", "kstar", "seed", "acc"]].rename(columns={"acc": "twin"})
    t = lat.merge(b, on=["L", "kstar", "seed"])
    mixed = t.groupby(["L", "kstar"]).isr_max.transform(lambda s: 0 < (s > HI).sum() < len(s))
    w = t[mixed.astype(bool)].copy()
    w["twin_c"] = w.twin - w.groupby(["L", "kstar"]).twin.transform("mean")
    return w


# ------------------------------------------------------------------ robustness / sensitivity / descriptive
def sensitivity(df, base):
    global P_MIN, N_MIN
    keep = (P_MIN, N_MIN)
    out = {}
    for p_min, n_min in [(0.998, 0.99), (0.9995, 0.99), (0.999, 0.985), (0.999, 0.995)]:
        P_MIN, N_MIN = p_min, n_min
        z = primary(label(df, base))
        key = f"P>={p_min},N>={n_min}"
        out[key] = {k: z.get(k) for k in ("verdict", "A1", "A2", "KA", "KB", "n_P", "n_N", "n_B")}
        if "A1_detail" in z:
            out[key].update({"A1_frac": z["A1_detail"]["frac"], "P_used_frac": z["P_used"]["frac"],
                             "N_used_frac": z["N_used"]["frac"], "fisher_p": z["fisher_one_sided_p"]})
    P_MIN, N_MIN = keep
    return out


def descriptive(df, lat, base):
    out = {}
    cs = cell_shares(lat).merge(base, on=["L", "kstar"], how="right")
    cs["zone"] = cs.base_mean.map(zone_of)
    rows = []
    for _, r in cs.iterrows():
        s = lat[(lat.L == r.L) & (lat.kstar == r.kstar)]
        used = R._frac(s.isr_max > HI)
        rows.append({"cell": f"L{int(r.L)}k{int(r.kstar)}", "base_mean": float(r.base_mean), "base_sd": float(r.base_sd),
                     "base_min": float(r.base_min), "zone": r.zone, "n_conv": int(len(s)), "used": used["hits"],
                     "share_used": used["frac"], "wilson95": used["wilson95"],
                     "bypassed": int((s.isr_max < LO).sum())})
    out["cells"] = rows
    out["isr_any_by_seed"] = {int(s): float(g.isr_max.mean()) for s, g in lat.groupby("seed")}
    allat = df[df.cond == "latent"]
    out["latent_converged_by_L"] = {int(L): f"{int(g.converged.sum())}/{len(g)}" for L, g in allat.groupby("L")}
    out["non_converged_latent"] = allat[~allat.converged][["name", "acc", "steps", "reached_final_stage"]].to_dict("records")
    out["identity_patch_maxdiff_max"] = float(allat.identity_patch_maxdiff.max()) if len(allat) else None
    out["zone_P_users"] = lat[(lat.zone == "P") & (lat.isr_max > HI)][["name", "base_mean", "acc", "isr_max",
                                                                         "isr_first"]].to_dict("records")
    out["zone_P_between_thresholds"] = lat[(lat.zone == "P") & (lat.isr_max >= LO) & (lat.isr_max <= HI)][
        ["name", "base_mean", "isr_max"]].to_dict("records")
    return out


# ------------------------------------------------------------------ figures
ZONE_BG = {"P": "#eef4fc", "N": "#fbf6e3"}


def _zones(ax):
    ax.axvspan(E_FLOOR * 0.8, 1 - P_MIN, color=ZONE_BG["P"], zorder=0)
    ax.axvspan(1 - P_MIN, 1 - N_MIN, color=ZONE_BG["N"], zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(E_FLOOR * 0.8, 0.05)
    ax.text(E_FLOOR * 0.9, 1.04, "zone P (b ≥ 0.999)", color=A.INK2, fontsize=7.5)
    ax.text((1 - P_MIN) * 1.08, 1.04, "zone N (0.99 ≤ b < 0.999)", color=A.INK2, fontsize=7.5)


def fig_cells(lat, base, figdir):
    cs = cell_shares(lat).merge(base, on=["L", "kstar"])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    _zones(ax)
    # cells whose points coincide share one label (otherwise the labels print on top of each other)
    cs["_x"] = np.maximum(1 - cs.base_mean, E_FLOOR)
    cs["_grp"] = list(zip(cs.share_used.round(3), np.round(np.log10(cs._x) / 0.1)))
    labels = {g: ", ".join(f"L{int(r.L)}k{int(r.kstar)}" for _, r in s.iterrows()) for g, s in cs.groupby("_grp")}
    for g, s in cs.groupby("_grp"):
        ax.annotate(labels[g], (s._x.min(), s.share_used.iloc[0]), xytext=(4, 6 if len(s) > 1 else 4),
                    textcoords="offset points", fontsize=7, color=A.INK2)
    for _, r in cs.iterrows():
        s = lat[(lat.L == r.L) & (lat.kstar == r.kstar)]
        h = int((s.isr_max > HI).sum())
        lo, hi = R.wilson(h, len(s))
        x = max(1 - r.base_mean, E_FLOOR)
        L = int(r.L)
        ax.errorbar(x, r.share_used, yerr=[[max(0.0, r.share_used - lo)], [max(0.0, hi - r.share_used)]], fmt="none",
                    ecolor=A.L_COLORS[L], elinewidth=1, alpha=0.6, zorder=2)
        ax.scatter(x, r.share_used, s=40, marker=A.L_MARKERS[L], color=A.L_COLORS[L], edgecolor=A.SURFACE, linewidth=0.8,
                   zorder=3)
    for L in LAYERS:
        ax.scatter([], [], marker=A.L_MARKERS[L], color=A.L_COLORS[L], label=f"L = {L}")
    ax.set_ylim(-0.04, 1.1)
    ax.set_xlabel("cell baseline error, 1 − mean baseline accuracy (log; ≤ 0.0001 at 0.0001)")
    ax.set_ylabel("share of converged latent runs\nwith ISR_any > 0.7 (Wilson 95%)")
    ax.set_title("Thought use by cell against the no-thought baseline's error", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR3_1_cells.png"))
    plt.close(fig)


def fig_runs(lat, figdir):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _zones(ax)
    rng = np.random.default_rng(9)
    x = np.clip(lat.e, E_FLOOR, None) * np.exp(rng.uniform(-0.1, 0.1, len(lat)))
    for L in LAYERS:
        s = (lat.L == L).values
        if s.any():
            ax.scatter(x[s], lat.isr_max[s], s=20, marker=A.L_MARKERS[L], color=A.L_COLORS[L], edgecolor=A.SURFACE,
                       linewidth=0.7, label=f"L = {L}", zorder=3)
    for t in (LO, HI):
        ax.axhline(t, color=A.GRID, linewidth=1, zorder=1)
    ax.set_ylim(-0.04, 1.1)
    ax.set_xlabel("baseline error of the run's cell (log; ≤ 0.0001 at 0.0001)")
    ax.set_ylabel("ISR_any (one point per\nconverged latent run)")
    ax.set_title("Run-level thought use", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR3_2_runs.png"))
    plt.close(fig)


def fig_twin(df, lat, u3, figdir):
    w = twin_table(df, lat)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for L in LAYERS:
        s = w[w.L == L]
        if not s.empty:
            ax.scatter(s.twin_c, s.isr_max, s=22, marker=A.L_MARKERS[L], color=A.L_COLORS[L], edgecolor=A.SURFACE,
                       linewidth=0.7, label=f"L = {L}")
    if "spearman_rho" in u3:
        ax.text(0.02, 0.33, f"Spearman ρ = {u3['spearman_rho']:.2f}\none-sided p = {u3['p_one_sided']:.3f}\n"
                f"n = {u3['n_runs']} runs", transform=ax.transAxes, fontsize=8, color=A.INK2, va="center",
                bbox=dict(facecolor=A.SURFACE, edgecolor="none", alpha=0.9), zorder=5)
    ax.set_xlabel("twin baseline accuracy minus its cell's mean")
    ax.set_ylabel("ISR_any of the latent run")
    ax.set_title("U3: does the paired twin predict thought use? (mixed cells)", loc="left", fontsize=9.5)
    if len(w):
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR3_3_twin.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def evaluate(df, prior, n_boot):
    """df: one round's runs (any cells; only CELLS are used). prior: earlier rounds' rows (or None)."""
    df = in_cells(df)
    base = cell_baseline(df)
    lat = label(df, base)
    prior_lat = None
    if prior is not None and not prior.empty:
        prior = in_cells(prior)
        prior_lat = prior[(prior.cond == "latent") & prior.converged]
    res = {"primary": primary(lat), "cluster_bootstrap_descriptive": cluster_bootstrap(lat, n_boot),
           "secondary": secondary(df, lat, prior_lat)}
    return res, lat, base, df


def load_prior(paths):
    parts = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    return pd.concat(parts, ignore_index=True) if parts else None


def main():
    with Q.r2_layers():
        _main()


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "results_r3", "runs"))
    p.add_argument("--out", default=os.path.join(ROOT, "results_r3"))
    p.add_argument("--prior", nargs="*", default=PRIOR)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--no_figs", action="store_true")
    a = p.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    raw_df, _ = R.load(a.runs)
    prior = load_prior(a.prior)
    res, lat, base, df = evaluate(raw_df, prior, a.boot)
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    base.assign(zone=base.base_mean.map(zone_of)).to_csv(os.path.join(a.out, "cells.csv"), index=False)
    res["sensitivity_zone_thresholds"] = sensitivity(df, base)
    if prior is not None:
        pooled = pd.concat([df[df.cond == "baseline"], in_cells(prior)[lambda d: d.cond == "baseline"]])
        res["robustness_pooled_baselines"] = primary(label(df, cell_baseline(pooled)))
    res["descriptive"] = descriptive(df, lat, base)
    res["n_runs"] = {c: int((df.cond == c).sum()) for c in ("baseline", "latent")}
    res["seeds"] = sorted(int(s) for s in df.seed.unique())
    if not a.no_figs:
        fig_cells(lat, base, figdir)
        fig_runs(lat, figdir)
        fig_twin(df, lat, res["secondary"].get("U3", {}), figdir)
    out = R.strip(res)
    json.dump(out, open(os.path.join(a.out, "analysis_r3.json"), "w"), indent=1, default=float)
    pr = out["primary"]
    md = [f"# R3 analysis (auto-generated)\n\nRuns: {out['n_runs']}, seeds {out['seeds'][0]}–{out['seeds'][-1]}\n",
          "## Verdict (H3, perfect vs near-perfect baseline)\n",
          f"**{pr['verdict']}** — A1 {pr['A1']}, A2 {pr['A2']}, KA {pr['KA']}, KB {pr['KB']}\n",
          "```\n" + json.dumps({k: out[k] for k in ("primary", "cluster_bootstrap_descriptive", "secondary")}, indent=1,
                              default=float) + "\n```\n",
          "## Robustness and sensitivity\n",
          "```\n" + json.dumps({k: out.get(k) for k in ("robustness_pooled_baselines", "sensitivity_zone_thresholds")},
                              indent=1, default=float) + "\n```\n",
          "## Cells\n",
          A.md_table(pd.DataFrame(out["descriptive"]["cells"]),
                     ["cell", "base_mean", "base_sd", "base_min", "zone", "n_conv", "used", "share_used", "bypassed"],
                     fmt=F4),
          "\n## Descriptive\n",
          "```\n" + json.dumps({k: v for k, v in out["descriptive"].items() if k != "cells"}, indent=1, default=float)
          + "\n```\n",
          "\n## All latent runs\n",
          A.md_table(df[df.cond == "latent"].merge(base[["L", "kstar", "base_mean"]], on=["L", "kstar"]),
                     ["name", "base_mean", "acc", "converged", "steps", "isr_first", "isr_max", "n_load_bearing"],
                     fmt=F4),
          "\n## All baseline runs\n", A.md_table(df[df.cond == "baseline"], ["name", "acc", "chance", "steps"])]
    open(os.path.join(a.out, "analysis_r3.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]))


if __name__ == "__main__":
    main()
