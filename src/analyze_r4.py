"""Round R4 analysis. Decision rules follow PREREG_R4.md exactly.

Reads results_r4/runs/*.json and writes results_r4/{summary.csv, cells.csv,
analysis_r4.json, analysis_r4.md, figures/*.png}.

Every run has two measurement points:
  snapshot - the end-of-curriculum model (the R1-R3 protocol): columns snap_*
  final    - after 3,000 extra steps with the learning rate decayed to 0: the plain columns

Usage: python src/analyze_r4.py [--runs results_r4/runs] [--out results_r4] [--boot 2000]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import analyze_r1 as R  # noqa: E402
import analyze_r2 as Q  # noqa: E402

plt = A.plt
ROOT = A.ROOT
LAYERS = Q.LAYERS                                    # 2, 3, 4, 5, 6
CELLS = [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3), (5, 4), (6, 2), (6, 3), (6, 4)]
R3_SHARED = [(3, 2), (4, 2), (4, 3), (5, 2), (5, 3), (6, 2), (6, 3), (6, 4)]

P_MIN, N_MIN = 0.999, 0.99           # zone P: b >= 0.999; zone N: 0.99 <= b < 0.999; zone B: b < 0.99
LO, HI = 0.3, 0.7                    # bypass: ISR_any < 0.3; use: ISR_any > 0.7
A1_FRAC = 0.90                       # A1: zone-P share bypassing >= 0.90
KA_FRAC = 0.20                       # KA: zone-P share using a thought > 0.20 falsifies
MIN_P_RUNS, MIN_P_CELLS = 40, 3      # evaluability of the primary
S1_MIN_CELL_RUNS, S1_MIN_CELLS = 10, 10
S3_R = 0.5
S4_MIN_RUNS = 20
ALPHA = 0.05
SEED_CLUSTER = 21
E_FLOOR = 1e-4
F4 = {k: "{:.4f}" for k in ("b_mean", "b_median", "b_min", "b_snap_mean", "b_snap_median", "acc", "snap_acc")}
R3_SUMMARY = os.path.join(ROOT, "results_r3", "summary.csv")


# ------------------------------------------------------------------ loading
def load(run_dir):
    """Run table with final-point columns (as in R1-R3) plus snapshot columns from each JSON's `snapshot`."""
    with Q.r2_layers():
        df, raw = R.load(run_dir)
    snap = {}
    for name, r in raw.items():
        s = r.get("snapshot")
        if s is None:
            continue
        row = {"snap_acc": s["acc_at_kstar"], "snap_converged": s["converged"],
               "curriculum_steps": s["curriculum_steps"], "extra_steps": r.get("extra_steps", 0),
               "extra_lr_decay": r.get("extra_lr_decay", False)}
        if "isr" in s:
            row["snap_isr_max"] = s["isr_max"]
        snap[name] = row
    if snap:
        df = df.merge(pd.DataFrame.from_dict(snap, orient="index").rename_axis("name").reset_index(), on="name",
                      how="left")
    return df, raw


def as_both_points(df):
    """Dry runs on earlier rounds (no extra training): treat the single measurement as both points."""
    df = df.copy()
    df["snap_acc"], df["snap_converged"], df["curriculum_steps"] = df.acc, df.converged, df.steps
    if "isr_max" in df:
        df["snap_isr_max"] = df.isr_max
    return df


def in_cells(df):
    return df[[(int(L), int(k)) in CELLS for L, k in zip(df.L, df.kstar)]].copy()


# ------------------------------------------------------------------ yardstick, zones, labelling
def cell_baseline(df):
    """Final-point and snapshot baseline summaries per cell. b = final-point mean (the preregistered yardstick)."""
    b = df[df.cond == "baseline"]
    g, gs = b.groupby(["L", "kstar"]).acc, b.groupby(["L", "kstar"]).snap_acc
    return pd.concat([g.mean().rename("b_mean"), g.median().rename("b_median"), g.min().rename("b_min"),
                      g.size().rename("n_base"), gs.mean().rename("b_snap_mean"), gs.median().rename("b_snap_median"),
                      gs.min().rename("b_snap_min")], axis=1).reset_index()


def zone_of(b, p_min=P_MIN, n_min=N_MIN):
    return "P" if b >= p_min else ("N" if b >= n_min else "B")


def label(df, base, point="final", yard="b_mean", p_min=P_MIN, n_min=N_MIN):
    """Converged latent runs at `point`, with the cell yardstick `yard` and the zone it implies."""
    conv, isr = ("converged", "isr_max") if point == "final" else ("snap_converged", "snap_isr_max")
    lat = df[(df.cond == "latent") & df[conv].astype(bool)].merge(base[["L", "kstar", yard]], on=["L", "kstar"],
                                                                   how="left")
    lat["b"] = lat[yard]
    lat["isr"] = lat[isr]
    lat["zone"] = lat.b.map(lambda v: zone_of(v, p_min, n_min))
    return lat


# ------------------------------------------------------------------ primary: A1, KA -> verdict
def primary(lat):
    P = lat[lat.zone == "P"]
    n_cells = int(P.groupby(["L", "kstar"]).ngroups) if len(P) else 0
    out = {"n_P": int(len(P)), "n_P_cells": n_cells, "n_N": int((lat.zone == "N").sum()),
           "n_B": int((lat.zone == "B").sum()),
           "zone_P_cells": sorted(f"L{int(L)}k{int(k)}" for L, k in P.groupby(["L", "kstar"]).groups)}
    for z in ("N", "B"):
        s = lat[lat.zone == z]
        out[f"{z}_used"] = R._frac(s.isr > HI)
        out[f"{z}_bypassed"] = R._frac(s.isr < LO)
    if len(P) < MIN_P_RUNS or n_cells < MIN_P_CELLS:
        out.update({k: "not evaluable" for k in ("A1", "KA", "verdict")})
        return out
    a1, used = R._frac(P.isr < LO), R._frac(P.isr > HI)
    out.update({"A1_detail": a1, "P_used": used,
                "A1": "holds" if a1["frac"] >= A1_FRAC else "fails",
                "KA": "TRIGGERED" if used["frac"] > KA_FRAC else "not triggered"})
    out["verdict"] = "falsified" if out["KA"] == "TRIGGERED" else ("supported" if out["A1"] == "holds" else "partial")
    return out


def cluster_bootstrap_P(lat, n_boot, seed=SEED_CLUSTER):
    """Descriptive: pooled zone-P shares (used, bypassed) with 95% intervals from resampling whole cells."""
    P = lat[lat.zone == "P"]
    if P.empty:
        return None
    cells = [g.isr.values for _, g in P.groupby(["L", "kstar"])]
    rng = np.random.default_rng(seed)
    bu, bb = [], []
    for _ in range(n_boot):
        s = np.concatenate([cells[i] for i in rng.integers(0, len(cells), len(cells))])
        bu.append((s > HI).mean())
        bb.append((s < LO).mean())
    return {"share_used": float((P.isr > HI).mean()), "share_used_ci95": np.percentile(bu, [2.5, 97.5]).tolist(),
            "share_bypassed": float((P.isr < LO).mean()), "share_bypassed_ci95": np.percentile(bb, [2.5, 97.5]).tolist(),
            "n_cells": len(cells),
            "per_cell": {f"L{int(L)}k{int(k)}": {"used": f"{int((g.isr > HI).sum())}/{len(g)}",
                                                 "bypassed": f"{int((g.isr < LO).sum())}/{len(g)}",
                                                 "b": float(g.b.iloc[0])}
                         for (L, k), g in P.groupby(["L", "kstar"])}}


# ------------------------------------------------------------------ secondary S1-S4
def cell_shares(lat):
    g = lat.groupby(["L", "kstar"])
    return pd.concat([g.isr.apply(lambda s: float((s > HI).mean())).rename("share_used"), g.size().rename("n_conv"),
                      g.b.first().rename("b")], axis=1).reset_index()


def s1_graded(lat):
    cs = cell_shares(lat)
    cs = cs[cs.n_conv >= S1_MIN_CELL_RUNS]
    if len(cs) < S1_MIN_CELLS:
        return {"status": "not evaluable", "n_cells": int(len(cs))}
    e = 1 - cs.b
    if e.nunique() < 2 or cs.share_used.nunique() < 2:
        return {"status": "not evaluable", "reason": "no variation", "n_cells": int(len(cs))}
    sp = spearmanr(e, cs.share_used, alternative="greater")
    return {"status": "holds" if (sp.statistic > 0 and sp.pvalue < ALPHA) else "fails",
            "spearman_rho": float(sp.statistic), "p_one_sided": float(sp.pvalue), "n_cells": int(len(cs)),
            "cells": [{"cell": f"L{int(r.L)}k{int(r.kstar)}", "e": float(1 - r.b), "share_used": float(r.share_used),
                       "n_conv": int(r.n_conv)} for _, r in cs.iterrows()]}


def switches(lat_both):
    u_s, u_f = lat_both.snap_isr_max > HI, lat_both.isr_max > HI
    return {"used_both": int((u_s & u_f).sum()), "used_to_not": int((u_s & ~u_f).sum()),
            "not_to_used": int((~u_s & u_f).sum()), "not_both": int((~u_s & ~u_f).sum()), "n": int(len(lat_both))}


def s2_extra_training(df, base):
    both = df[(df.cond == "latent") & df.converged.astype(bool) & df.snap_converged.astype(bool)].merge(
        base[["L", "kstar", "b_mean"]], on=["L", "kstar"])
    both["zone"] = both.b_mean.map(zone_of)
    sw = switches(both)
    d, i = sw["used_to_not"], sw["not_to_used"]
    p = float(binomtest(d, d + i, 0.5).pvalue) if d + i else 1.0
    outcome = "no detectable change" if p >= ALPHA else ("decrease" if d > i else "increase")
    return {"outcome": outcome, "mcnemar_exact_p_two_sided": p, **sw,
            "by_zone": {z: switches(g) for z, g in both.groupby("zone")},
            "by_cell": {f"L{int(L)}k{int(k)}": switches(g) for (L, k), g in both.groupby(["L", "kstar"])}}


def s3_r3_pattern(df, r3):
    if r3 is None or r3.empty:
        return {"status": "not evaluable", "reason": "no R3 data"}
    snap = df[(df.cond == "latent") & df.snap_converged.astype(bool)]
    a = snap.groupby(["L", "kstar"]).snap_isr_max.apply(lambda s: float((s > HI).mean())).rename("r4_snapshot")
    r3l = r3[(r3.cond == "latent") & r3.converged.astype(bool)]
    b = r3l.groupby(["L", "kstar"]).isr_max.apply(lambda s: float((s > HI).mean())).rename("r3")
    m = pd.concat([a, b], axis=1, join="inner").reset_index()
    m = m[[(int(L), int(k)) in R3_SHARED for L, k in zip(m.L, m.kstar)]]
    if len(m) < len(R3_SHARED) or m.r4_snapshot.nunique() < 2 or m.r3.nunique() < 2:
        return {"status": "not evaluable", "n_cells": int(len(m))}
    r = float(pearsonr(m.r4_snapshot, m.r3)[0])
    return {"status": "holds" if r >= S3_R else "fails", "pearson_r": r, "n_cells": int(len(m)),
            "cells": m.round(4).to_dict("records")}


def s4_training_length(df):
    snap = df[(df.cond == "latent") & df.snap_converged.astype(bool)].copy()
    used = snap.snap_isr_max > HI
    mixed = snap.assign(u=used).groupby(["L", "kstar"]).u.transform(lambda s: 0 < s.sum() < len(s)).astype(bool)
    w = snap[mixed].copy()
    if len(w) < S4_MIN_RUNS:
        return {"status": "not evaluable", "n_runs": int(len(w))}
    w["steps_c"] = w.curriculum_steps - w.groupby(["L", "kstar"]).curriculum_steps.transform("median")
    if w.steps_c.nunique() < 2:
        return {"status": "not evaluable", "reason": "no variation in curriculum length", "n_runs": int(len(w))}
    sp = spearmanr(w.steps_c, w.snap_isr_max, alternative="less")
    return {"status": "holds" if (sp.statistic < 0 and sp.pvalue < ALPHA) else "fails",
            "spearman_rho": float(sp.statistic), "p_one_sided": float(sp.pvalue), "n_runs": int(len(w)),
            "mixed_cells": sorted({f"L{int(L)}k{int(k)}" for L, k in zip(w.L, w.kstar)}),
            "mean_steps_c_users": float(w[w.snap_isr_max > HI].steps_c.mean()),
            "mean_steps_c_nonusers": float(w[w.snap_isr_max <= HI].steps_c.mean())}


# ------------------------------------------------------------------ robustness, comparison, descriptive
def _brief(p):
    keys = ("verdict", "A1", "KA", "n_P", "n_P_cells", "n_N", "n_B", "zone_P_cells")
    out = {k: p.get(k) for k in keys}
    if "A1_detail" in p:
        out.update({"A1_frac": p["A1_detail"]["frac"], "P_used_frac": p["P_used"]["frac"]})
    return out


def robustness(df, base):
    return {"zones_from_cell_median": _brief(primary(label(df, base, yard="b_median"))),
            "zone_P_at_0.998": _brief(primary(label(df, base, p_min=0.998))),
            "zone_P_at_0.9995": _brief(primary(label(df, base, p_min=0.9995))),
            "thought_use_at_snapshot_new_yardstick": _brief(primary(label(df, base, point="snapshot")))}


def old_protocol(df, base):
    """R1-R3's protocol: zones from snapshot baselines, thought use at the snapshot."""
    return _brief(primary(label(df, base, point="snapshot", yard="b_snap_mean")))


def twin_descriptive(df, lat):
    b = df[df.cond == "baseline"][["L", "kstar", "seed", "acc"]].rename(columns={"acc": "twin"})
    t = lat.merge(b, on=["L", "kstar", "seed"])
    mixed = t.groupby(["L", "kstar"]).isr.transform(lambda s: 0 < (s > HI).sum() < len(s)).astype(bool)
    w = t[mixed].copy()
    if len(w) < 10 or w.twin.nunique() < 2:
        return {"n_runs": int(len(w))}
    w["twin_c"] = w.twin - w.groupby(["L", "kstar"]).twin.transform("mean")
    sp = spearmanr(w.twin_c, w.isr)
    return {"n_runs": int(len(w)), "spearman_rho": float(sp.statistic), "p_two_sided": float(sp.pvalue)}


def descriptive(df, lat, base):
    out = {}
    snap = df[(df.cond == "latent") & df.snap_converged.astype(bool)]
    rows = []
    for _, c in base.iterrows():
        f = lat[(lat.L == c.L) & (lat.kstar == c.kstar)]
        s = snap[(snap.L == c.L) & (snap.kstar == c.kstar)]
        rows.append({"cell": f"L{int(c.L)}k{int(c.kstar)}", "b_mean": float(c.b_mean), "b_median": float(c.b_median),
                     "b_min": float(c.b_min), "b_snap_mean": float(c.b_snap_mean),
                     "b_snap_median": float(c.b_snap_median), "zone": zone_of(c.b_mean),
                     "n_conv": int(len(f)), "used": int((f.isr > HI).sum()), "bypassed": int((f.isr < LO).sum()),
                     "n_conv_snap": int(len(s)), "used_snap": int((s.snap_isr_max > HI).sum()),
                     "bypassed_snap": int((s.snap_isr_max < LO).sum())})
    out["cells"] = rows
    b = df[df.cond == "baseline"]
    out["baseline_gain_from_extra_training"] = {
        "mean": float((b.acc - b.snap_acc).mean()), "min": float((b.acc - b.snap_acc).min()),
        "n_final_below_snapshot": int((b.acc < b.snap_acc).sum()),
        "n_below_0.999_snapshot": int((b.snap_acc < 0.999).sum()), "n_below_0.999_final": int((b.acc < 0.999).sum()),
        "lowest_final": b.nsmallest(5, "acc")[["name", "snap_acc", "acc"]].to_dict("records")}
    allat = df[df.cond == "latent"]
    out["latent_converged_by_L"] = {int(L): {"final": f"{int(g.converged.sum())}/{len(g)}",
                                             "snapshot": f"{int(g.snap_converged.sum())}/{len(g)}"}
                                    for L, g in allat.groupby("L")}
    out["non_converged_latent_final"] = allat[~allat.converged.astype(bool)][["name", "acc", "snap_acc"]].to_dict(
        "records")
    out["identity_patch_maxdiff_max"] = float(allat.identity_patch_maxdiff.max()) if len(allat) else None
    out["zone_P_users"] = lat[(lat.zone == "P") & (lat.isr > HI)][["name", "b", "acc", "isr", "snap_isr_max"]].to_dict(
        "records")
    out["twin_descriptive"] = twin_descriptive(df, lat)
    return out


# ------------------------------------------------------------------ figures
ZONE_BG = {"P": "#eef4fc", "N": "#fbf6e3"}


def _zones(ax):
    ax.axvspan(E_FLOOR * 0.8, 1 - P_MIN, color=ZONE_BG["P"], zorder=0)
    ax.axvspan(1 - P_MIN, 1 - N_MIN, color=ZONE_BG["N"], zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(E_FLOOR * 0.8, 0.12)
    ax.text(E_FLOOR * 0.9, 1.04, "zone P (b ≥ 0.999)", color=A.INK2, fontsize=7.5)
    ax.text((1 - P_MIN) * 1.08, 1.04, "zone N", color=A.INK2, fontsize=7.5)


def fig_cells(df, base, figdir):
    """Each cell twice: old protocol (snapshot baselines, snapshot thought use) and fixed budget (final, final)."""
    old = cell_shares(label(df, base, point="snapshot", yard="b_snap_mean"))
    new = cell_shares(label(df, base))
    m = old.merge(new, on=["L", "kstar"], suffixes=("_old", "_new"))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _zones(ax)
    labels = {}  # cells that land on the same point share one label
    for _, r in m.iterrows():
        x0, x1 = max(1 - r.b_old, E_FLOOR), max(1 - r.b_new, E_FLOOR)
        ax.annotate("", (x1, r.share_used_new), (x0, r.share_used_old),
                    arrowprops=dict(arrowstyle="->", color=A.INK2, lw=0.8, alpha=0.6), zorder=2)
        ax.scatter(x0, r.share_used_old, s=34, facecolor=A.SURFACE, edgecolor=A.INK2, linewidth=1.1, zorder=3)
        ax.scatter(x1, r.share_used_new, s=40, color="#2a78d6", edgecolor=A.SURFACE, linewidth=0.8, zorder=4)
        labels.setdefault((round(x1, 9), round(r.share_used_new, 9)), []).append(f"L{int(r.L)}k{int(r.kstar)}")
    for (x1, y1), names in labels.items():
        ax.annotate(", ".join(names), (x1, y1), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=A.INK2)
    ax.scatter([], [], s=34, facecolor=A.SURFACE, edgecolor=A.INK2, label="old protocol (end of curriculum)")
    ax.scatter([], [], s=40, color="#2a78d6", label="fixed budget (after extra training)")
    ax.set_ylim(-0.04, 1.1)
    ax.set_xlabel("cell baseline error, 1 − mean baseline accuracy (log; ≤ 0.0001 at 0.0001)")
    ax.set_ylabel("share of converged latent runs\nwith ISR_any > 0.7")
    ax.set_title("Thought use by cell: old protocol vs fixed training budget", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR4_1_cells.png"))
    plt.close(fig)


def fig_switch(df, figdir):
    both = df[(df.cond == "latent") & df.converged.astype(bool) & df.snap_converged.astype(bool)]
    fig, ax = plt.subplots(figsize=(5.6, 5))
    rng = np.random.default_rng(3)
    for L in LAYERS:
        s = both[both.L == L]
        if s.empty:
            continue
        j = rng.uniform(-0.012, 0.012, (2, len(s)))
        ax.scatter(s.snap_isr_max + j[0], s.isr_max + j[1], s=18, marker=A.L_MARKERS[L], color=A.L_COLORS[L],
                   edgecolor=A.SURFACE, linewidth=0.6, label=f"L = {L}", zorder=3)
    for t in (LO, HI):
        ax.axhline(t, color=A.GRID, lw=1, zorder=1)
        ax.axvline(t, color=A.GRID, lw=1, zorder=1)
    ax.plot([0, 1], [0, 1], color=A.GRID, lw=1, ls="--", zorder=1)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("ISR_any at the end of the curriculum (old protocol)")
    ax.set_ylabel("ISR_any after extra training")
    ax.set_title("Does extra training change thought use? (one point per run)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "figR4_2_switch.png"))
    plt.close(fig)


# ------------------------------------------------------------------ evaluate / main
def evaluate(df, r3, n_boot):
    """df: one round's runs with final and snapshot columns (only CELLS are used). r3: R3 summary rows or None."""
    df = in_cells(df)
    base = cell_baseline(df)
    lat = label(df, base)
    res = {"primary": primary(lat), "zone_P_cluster_bootstrap_descriptive": cluster_bootstrap_P(lat, n_boot),
           "secondary": {"S1": s1_graded(lat), "S2": s2_extra_training(df, base), "S3": s3_r3_pattern(df, r3),
                         "S4": s4_training_length(df)}}
    return res, lat, base, df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "results_r4", "runs"))
    p.add_argument("--out", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--r3", default=R3_SUMMARY)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--no_figs", action="store_true")
    p.add_argument("--dry_summary", default=None,
                   help="dry run: a summary.csv from an earlier round, treated as both measurement points")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    if a.dry_summary:
        raw_df = as_both_points(pd.read_csv(a.dry_summary))
    else:
        raw_df, _ = load(a.runs)
    r3 = pd.read_csv(a.r3) if a.r3 and os.path.exists(a.r3) else None
    res, lat, base, df = evaluate(raw_df, r3, a.boot)
    res["robustness"] = robustness(df, base)
    res["old_protocol_for_comparison"] = old_protocol(df, base)
    res["descriptive"] = descriptive(df, lat, base)
    res["n_runs"] = {c: int((df.cond == c).sum()) for c in ("baseline", "latent")}
    res["seeds"] = sorted(int(s) for s in df.seed.unique())
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    base.assign(zone=base.b_mean.map(zone_of)).to_csv(os.path.join(a.out, "cells.csv"), index=False)
    if not a.no_figs:
        fig_cells(df, base, os.path.join(a.out, "figures"))
        fig_switch(df, os.path.join(a.out, "figures"))
    out = R.strip(res)
    json.dump(out, open(os.path.join(a.out, "analysis_r4.json"), "w"), indent=1, default=float)
    pr = out["primary"]
    md = [f"# R4 analysis (auto-generated)\n\nRuns: {out['n_runs']}, seeds {out['seeds'][0]}–{out['seeds'][-1]}\n",
          "## Verdict (H4: fully trained baselines, multi-step cells)\n",
          f"**{pr['verdict']}** — A1 {pr['A1']}, KA {pr['KA']}\n",
          "```\n" + json.dumps({k: out[k] for k in ("primary", "zone_P_cluster_bootstrap_descriptive", "secondary")},
                              indent=1, default=float) + "\n```\n",
          "## Robustness and the old protocol\n",
          "```\n" + json.dumps({k: out[k] for k in ("robustness", "old_protocol_for_comparison")}, indent=1,
                              default=float) + "\n```\n",
          "## Cells\n",
          A.md_table(pd.DataFrame(out["descriptive"]["cells"]),
                     ["cell", "b_mean", "b_median", "b_min", "b_snap_mean", "zone", "n_conv", "used", "bypassed",
                      "n_conv_snap", "used_snap", "bypassed_snap"], fmt=F4),
          "\n## Descriptive\n",
          "```\n" + json.dumps({k: v for k, v in out["descriptive"].items() if k != "cells"}, indent=1, default=float)
          + "\n```\n",
          "\n## All latent runs\n",
          A.md_table(df[df.cond == "latent"], ["name", "snap_acc", "acc", "converged", "curriculum_steps",
                                               "snap_isr_max", "isr_max"], fmt=F4),
          "\n## All baseline runs\n",
          A.md_table(df[df.cond == "baseline"], ["name", "snap_acc", "acc", "curriculum_steps"], fmt=F4)]
    open(os.path.join(a.out, "analysis_r4.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]))


if __name__ == "__main__":
    main()
