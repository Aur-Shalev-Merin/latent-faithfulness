"""Aggregate run JSONs -> results/summary.csv, results/cells.csv,
results/analysis.json, results/analysis.md and results/figures/*.png.

Decision rules follow PREREG.md, Part B, exactly.

Usage: python src/analyze.py [--runs results/runs] [--boot 2000]
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = [1, 2, 3, 4, 6]
KS = [1, 2, 3, 4, 5, 6]
THR_LO, THR_HI, CONV = 0.3, 0.7, 0.95
SHARP_B = 2 * math.log(7 / 3)          # slope at which the 0.3 -> 0.7 rise spans 1 gap unit
B_BOUND = 20.0

# Palette (reference instance, light mode): text inks, surface, series slots, blue ramp.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#9c9c9c"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", RAMP)
L_COLORS = {1: "#84b9f3", 2: "#519ced", 3: "#2370cd", 4: "#1757ac", 6: "#0e3d7e"}   # ordinal ramp
L_MARKERS = {1: "v", 2: "o", 3: "s", 4: "D", 6: "^"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ loading
def load_runs(run_dir):
    rows, raw = [], {}
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        r = json.load(open(path))
        c = r["config"]
        if c.get("extra_thoughts", 0) or c.get("d", 64) != 64 or "_" in r["name"].split("_s")[-1]:
            continue                                  # Phase 1 grid only
        raw[r["name"]] = r
        row = {"name": r["name"], "L": c["L"], "kstar": c["kstar"], "cond": c["cond"], "seed": c["seed"],
               "acc": r["acc_at_kstar"], "chance": r["chance_at_kstar"], "converged": r["converged"],
               "steps": r["steps"], "reached_final_stage": r["reached_final_stage"],
               "wallclock_s": r["wallclock_s"], "torch": r["env"]["torch"]}
        for kk, v in r.get("acc_by_k", {}).items():
            row[f"acc_k{kk}"] = v
        if c["cond"] == "latent":
            k = c["kstar"]
            row["isr_first"] = r["isr_first"]
            row["isr_mean"] = r["isr_mean"]
            for j in range(1, k + 1):
                o = r["isr_outcomes"][str(j)]
                row[f"isr_j{j}"] = r["isr"][str(j)]
                row[f"bypass_j{j}"] = o["A"] / sum(o.values())
                row[f"other_j{j}"] = o["other"] / sum(o.values())
                row[f"abl_mean_drop_j{j}"] = r["ablation_mean_drop"][str(j)]
                row[f"abl_zero_drop_j{j}"] = r["ablation_zero_drop"][str(j)]
                row[f"probe_t{j}_hop{j}"] = r["probe"][j - 1][j]
                row[f"probe_t{j}_hop0"] = r["probe"][j - 1][0]
                row[f"probe_t{j}_hopk"] = r["probe"][j - 1][k]
            row["isr_first_both_correct"] = r["isr_detail"]["1"]["isr_both_clean_correct"]
            isrs = [r["isr"][str(j)] for j in range(1, k + 1)]
            row["isr_max"] = max(isrs)
            row["n_load_bearing"] = int(sum(v > 0.5 for v in isrs))
            row["first_load_bearing_j"] = next((j for j, v in enumerate(isrs, 1) if v > 0.5), 0)
            row["probe_t1_hop1"] = r["probe"][0][1]
            row["identity_patch_maxdiff"] = r["identity_patch"]["maxdiff"]
            att = r["attn_to_x"]
            nl = len(att)
            row["attn_x_EOT_max_layers"] = max(att[str(l)]["EOT"] for l in range(1, nl + 1))
            row["attn_x_EOT_mean_layers"] = float(np.mean([att[str(l)]["EOT"] for l in range(1, nl + 1)]))
            row["attn_x_BOT_max_layers"] = max(att[str(l)]["BOT"] for l in range(1, nl + 1))
            if k >= 2:   # positions t1..t_{k-1} compute thoughts 2..k
                row["attn_x_later_thoughts_max_layers"] = float(np.mean(
                    [max(att[str(l)][f"t{j}"] for l in range(1, nl + 1)) for j in range(1, k)]))
            for l in range(1, nl + 1):
                row[f"attn_x_EOT_layer{l}"] = att[str(l)]["EOT"]
        rows.append(row)
    return pd.DataFrame(rows), raw


# ------------------------------------------------------------------ cell table / D*
def cell_tables(df):
    base = df[df.cond == "baseline"].groupby(["L", "kstar"]).agg(
        base_acc_mean=("acc", "mean"), base_acc_min=("acc", "min"), base_acc_max=("acc", "max"),
        base_n=("acc", "size"), chance=("chance", "first")).reset_index()
    dstar = {}
    for L in LAYERS:
        b = base[base.L == L]
        ok = b[b.base_acc_mean >= CONV].kstar.tolist()
        dstar[L] = int(max(ok)) if ok else 0
    nonmono = {}
    for L in LAYERS:
        b = base[base.L == L].sort_values("kstar")
        passing = (b.base_acc_mean >= CONV).tolist()
        nonmono[L] = any((not passing[i]) and passing[i + 1] for i in range(len(passing) - 1))
    lat = df[df.cond == "latent"]
    rows = []
    for (L, k), g in lat.groupby(["L", "kstar"]):
        conv = g[g.converged]
        row = {"L": L, "kstar": k, "gap": k - dstar.get(L, 0), "lat_n": len(g), "n_converged": len(conv),
               "eligible": len(conv) >= 2,
               "lat_acc_mean": g.acc.mean(), "lat_acc_min": g.acc.min(), "lat_acc_max": g.acc.max()}
        if len(conv):
            for m in ["isr_first", "isr_mean"]:
                row[f"{m}_cell"] = conv[m].mean()
                row[f"{m}_min"] = conv[m].min()
                row[f"{m}_max"] = conv[m].max()
            row["isr_first_all_seeds_mean"] = g.isr_first.mean()
            row["attn_x_EOT_max_layers"] = conv.attn_x_EOT_max_layers.mean()
            row["abl_mean_drop_j1"] = conv.abl_mean_drop_j1.mean()
            row["abl_zero_drop_j1"] = conv.abl_zero_drop_j1.mean()
        rows.append(row)
    cells = pd.DataFrame(rows).merge(base, on=["L", "kstar"], how="outer").sort_values(["L", "kstar"])
    return cells, dstar, nonmono


# ------------------------------------------------------------------ decision rules
def rule(cells_sub, pred, n_needed_label):
    n = len(cells_sub)
    if n == 0:
        return {"status": "not evaluable", "n_cells": 0, "n_meeting": 0}
    hits = int(pred(cells_sub["isr_first_cell"]).sum())
    return {"n_cells": n, "n_meeting": hits, "frac": hits / n, "label": n_needed_label,
            "cells": [f"L{int(r.L)}k{int(r.kstar)}={r.isr_first_cell:.3f}" for r in cells_sub.itertuples()]}


def decide(cells):
    el = cells[cells.eligible == True]  # noqa: E712
    lo, hi = el[el.gap <= 0], el[el.gap >= 1]
    out = {}
    p1 = rule(lo, lambda s: s < THR_LO, "ISR_first < 0.3")
    p2 = rule(hi, lambda s: s > THR_HI, "ISR_first > 0.7")
    f1 = rule(lo, lambda s: s > THR_HI, "ISR_first > 0.7")
    f2 = rule(hi, lambda s: s < THR_LO, "ISR_first < 0.3")
    for name, r in [("P1", p1), ("P2", p2)]:
        if r.get("status") != "not evaluable":
            r["status"] = ("supported" if r["n_meeting"] == r["n_cells"] else
                           "partially supported" if r["n_meeting"] > r["n_cells"] / 2 else "not supported")
        out[name] = r
    for name, r in [("F1", f1), ("F2", f2)]:
        if r.get("status") != "not evaluable":
            r["status"] = "TRIGGERED" if r["n_meeting"] > r["n_cells"] / 2 else "not triggered"
        out[name] = r
    out["H1_falsified"] = out["F1"]["status"] == "TRIGGERED" or out["F2"]["status"] == "TRIGGERED"
    return out


# ------------------------------------------------------------------ logistic fit
def fit_logistic(x, y):
    x, y = np.asarray(x, float), np.clip(np.asarray(y, float), 0, 1)

    def nll(p):
        z = p[0] + p[1] * x
        lp = -np.logaddexp(0, -z)
        lq = -np.logaddexp(0, z)
        return -np.mean(y * lp + (1 - y) * lq)

    best = None
    for b0 in (0.5, 2.0, 8.0, -1.0):
        r = minimize(nll, x0=[0.0, b0], method="L-BFGS-B", bounds=[(-100, 100), (-B_BOUND, B_BOUND)])
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1])


B_GRID = np.geomspace(0.05, B_BOUND, 60)
M_GRID = np.arange(-6.0, 7.0001, 0.05)
_S_CACHE = {}


def fit_logistic4(x, y):
    """4-parameter logistic ISR = lo + (hi - lo) * sigma(b (gap - m)).
    Least squares; (b, m) on a grid (b log-spaced in [0.05, 20], m in [-6, 7]
    step 0.05), lo and hi in closed form given (b, m), constrained to
    0 <= lo <= hi <= 1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    key = tuple(np.round(x, 6))
    if key not in _S_CACHE:
        z = B_GRID[:, None, None] * (x[None, None, :] - M_GRID[None, :, None])
        _S_CACHE[key] = 1 / (1 + np.exp(-z))                      # (nb, nm, n)
    S = _S_CACHE[key]
    n = len(x)
    s1, s2 = S.sum(-1), (S * S).sum(-1)
    sy, ysum = (S * y).sum(-1), y.sum()
    # p = lo + d * s, d = hi - lo: normal equations
    det = n * s2 - s1 * s1
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    d = (n * sy - s1 * ysum) / det
    lo = (ysum - d * s1) / n
    d = np.clip(d, 0, 1)
    lo = np.clip(lo, 0, 1)
    d = np.minimum(d, 1 - lo)
    pred = lo[..., None] + d[..., None] * S
    sse = ((pred - y) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(sse), sse.shape)
    return {"lo": float(lo[i, j]), "hi": float(lo[i, j] + d[i, j]), "b": float(B_GRID[i]), "m": float(M_GRID[j])}


def logistic_analysis(df, cells, n_boot, seed=0):
    el = cells[cells.eligible == True]  # noqa: E712
    lat = df[(df.cond == "latent") & df.converged]
    lat = lat.merge(el[["L", "kstar", "gap"]], on=["L", "kstar"])
    if lat.empty or lat.gap.nunique() < 2:
        return {"status": "not evaluable", "n_runs": len(lat)}, lat
    a, b = fit_logistic(lat.gap, lat.isr_first)
    f4 = fit_logistic4(lat.gap, lat.isr_first)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in lat.groupby(["L", "kstar"])]
    boots, boots4 = [], []
    for _ in range(n_boot):
        parts = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups]
        s = pd.concat(parts)
        boots.append(fit_logistic(s.gap, s.isr_first))
        q = fit_logistic4(s.gap, s.isr_first)
        boots4.append([q["lo"], q["hi"], q["b"], q["m"]])
    boots, boots4 = np.array(boots), np.array(boots4)
    b_lo, b_hi = np.percentile(boots[:, 1], [2.5, 97.5])
    b4_lo, b4_hi = np.percentile(boots4[:, 2], [2.5, 97.5])
    m4_lo, m4_hi = np.percentile(boots4[:, 3], [2.5, 97.5])
    rise_lo = float(np.percentile(boots4[:, 1] - boots4[:, 0], 2.5))
    both_sides = (lat.gap <= 0).sum() > 0 and (lat.gap >= 1).sum() > 0
    rise = f4["hi"] - f4["lo"]
    if not both_sides:
        status = "not evaluable"
    elif b_lo <= 0 or b <= 0:
        status = "not supported"
    elif rise >= 0.4 and b4_lo >= SHARP_B and m4_lo >= -0.5 and m4_hi <= 1.5:
        status = "supported (sharp)"
    else:
        status = "ambiguous / graded"
    res = {"status": status, "n_runs": len(lat), "n_boot": n_boot,
           "logit2": {"a": a, "b": b, "b_ci95": [float(b_lo), float(b_hi)],
                      "midpoint": (-a / b if abs(b) > 1e-9 else float("nan")),
                      "b_at_bound": abs(b) >= B_BOUND - 1e-3},
           "logit4": {**f4, "rise": rise, "rise_ci95_lo": rise_lo, "b_ci95": [float(b4_lo), float(b4_hi)],
                      "m_ci95": [float(m4_lo), float(m4_hi)],
                      "frac_boot_b_at_bound": float(np.mean(boots4[:, 2] >= B_BOUND - 1e-3))},
           "boot_a_b": boots.tolist(), "boot4": boots4.tolist()}
    return res, lat


# ------------------------------------------------------------------ figures
def _heat(ax, M, title, annot, vmin=0, vmax=1, mask=None, cbar_label=None, fig=None):
    im = ax.imshow(M, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(KS))); ax.set_yticks(range(len(LAYERS)))
    ax.set_yticklabels([f"L={L}" for L in LAYERS])
    ax.set_title(title, loc="left")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if mask is not None and mask[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#efefef", edgecolor=SURFACE,
                                       hatch="///", linewidth=0))
            txt = annot[i][j]
            if txt:
                v = M[i, j]
                dark = (not np.isnan(v)) and (v - vmin) / (vmax - vmin) > 0.55 and not (mask is not None and mask[i, j])
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#ffffff" if dark else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.outline.set_visible(False)
        if cbar_label:
            cb.set_label(cbar_label, color=INK2)
    return im


def fig1(cells, out):
    chance = cells.groupby("kstar").chance.first().reindex(KS)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.6))
    for ax, (col, mn, mx, title) in zip(axes, [("base_acc_mean", "base_acc_min", "base_acc_max", "Baseline (T = 0): accuracy at k*"),
                                               ("lat_acc_mean", "lat_acc_min", "lat_acc_max", "Latent (T = k): accuracy at k*")]):
        M = np.full((len(LAYERS), len(KS)), np.nan)
        annot = [["" for _ in KS] for _ in LAYERS]
        for r in cells.itertuples():
            i, j = LAYERS.index(r.L), KS.index(r.kstar)
            v = getattr(r, col)
            M[i, j] = v
            annot[i][j] = f"{v:.2f}\n[{getattr(r, mn):.2f}–{getattr(r, mx):.2f}]"
        _heat(ax, M, title, annot, fig=fig, cbar_label="accuracy (mean over 3 seeds)")
        ax.set_xticklabels([f"k*={k}\nchance {chance[k]:.2f}" for k in KS], fontsize=7.5)
        for i in range(len(LAYERS)):
            for j in range(len(KS)):
                if M[i, j] >= CONV:
                    ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=1.2))
    fig.text(0.01, -0.06, "Cells show mean [min–max] over seeds. Outlined cells: mean ≥ 0.95. "
             "Chance = accuracy of the best x-blind predictor (majority f^k value given f).", color=INK2, fontsize=8)
    fig.savefig(os.path.join(out, "fig1_accuracy_heatmaps.png"))
    plt.close(fig)


def fig2(cells, dstar, out):
    M = np.full((len(LAYERS), len(KS)), np.nan)
    mask = np.zeros_like(M, dtype=bool)
    annot = [["" for _ in KS] for _ in LAYERS]
    for r in cells.itertuples():
        i, j = LAYERS.index(r.L), KS.index(r.kstar)
        nconv = int(r.n_converged) if not pd.isna(r.n_converged) else 0
        if r.eligible == True and not pd.isna(r.isr_first_cell):  # noqa: E712
            M[i, j] = r.isr_first_cell
            annot[i][j] = f"{r.isr_first_cell:.2f}\n[{r.isr_first_min:.2f}–{r.isr_first_max:.2f}]"
        else:
            mask[i, j] = True
            extra = f"\nISR {r.isr_first_cell:.2f}" if nconv == 1 else ""
            annot[i][j] = f"{nconv}/3 conv{extra}"
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    _heat(ax, M, "ISR_first (patch thought 1): mean over converged seeds", annot, mask=mask, fig=fig,
          cbar_label="interchange success rate")
    ax.set_xticklabels([f"k*={k}" for k in KS])
    # D*(L) boundary: cells right of the line have gap >= 1
    xs, ys = [], []
    for i, L in enumerate(LAYERS):
        x = dstar[L] + 0.5 - 1   # column index of k = D* is D*-1; boundary at its right edge
        xs += [x, x]; ys += [i - 0.5, i + 0.5]
    ax.plot(xs, ys, color=ORANGE, linewidth=2.5, solid_capstyle="butt")
    ax.set_xlim(-0.5, len(KS) - 0.5)
    fig.text(0.01, -0.07, "Orange line = D*(L): cells to its right have gap ≥ 1 (depth alone fails). Cells show mean [min–max] over converged seeds.\n"
             "Hatched: fewer than 2 of 3 latent seeds converged (excluded from the falsification tests).",
             color=INK2, fontsize=8)
    fig.savefig(os.path.join(out, "fig2_isr_first_heatmap.png"))
    plt.close(fig)


def fig3(lat, logit, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rng = np.random.default_rng(1)
    if not lat.empty:
        gx = np.linspace(lat.gap.min() - 0.5, lat.gap.max() + 0.5, 300)
        if "boot4" in logit:
            b4 = np.array(logit["boot4"])
            curves = b4[:, :1] + (b4[:, 1:2] - b4[:, :1]) / (1 + np.exp(-b4[:, 2:3] * (gx[None] - b4[:, 3:4])))
            lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
            ax.fill_between(gx, lo, hi, color=NEUTRAL, alpha=0.25, linewidth=0, label="4-param fit, bootstrap 95% band")
            q = logit["logit4"]
            ax.plot(gx, q["lo"] + (q["hi"] - q["lo"]) / (1 + np.exp(-q["b"] * (gx - q["m"]))), color=INK, linewidth=2,
                    label=f"4-param logistic: b = {q['b']:.2f}, midpoint = {q['m']:.2f}")
            l2 = logit["logit2"]
            ax.plot(gx, 1 / (1 + np.exp(-(l2["a"] + l2["b"] * gx))), color=INK2, linewidth=1.2,
                    label=f"2-param logistic (spec): b = {l2['b']:.2f} [{l2['b_ci95'][0]:.2f}, {l2['b_ci95'][1]:.2f}]")
        for L in LAYERS:
            s = lat[lat.L == L]
            if s.empty:
                continue
            ax.scatter(s.gap + rng.uniform(-0.15, 0.15, len(s)), s.isr_first, s=34, marker=L_MARKERS[L],
                       color=L_COLORS[L], edgecolor=SURFACE, linewidth=1, label=f"L = {L}", zorder=3)
    for t in (THR_LO, THR_HI):
        ax.axhline(t, color=GRID, linewidth=1, zorder=0)
        ax.text(ax.get_xlim()[0] if not lat.empty else 0, t + 0.01, f" {t}", color=INK2, fontsize=7.5, va="bottom")
    ax.axvline(0.5, color=ORANGE, linewidth=1.5, zorder=0)
    ax.text(0.55, 1.03, "depth fails →", color=INK2, fontsize=8, va="bottom")
    ax.text(0.45, 1.03, "← depth suffices", color=INK2, fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("gap = k* − D*(L)")
    ax.set_ylabel("ISR_first (one point per converged run)")
    ax.set_ylim(-0.03, 1.1)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="center right", bbox_to_anchor=(1.42, 0.5))
    ax.set_title("ISR_first against gap (eligible cells only, pooled over L)", loc="left")
    fig.savefig(os.path.join(out, "fig3_isr_vs_gap.png"))
    plt.close(fig)


def pick_representative(cells):
    el = cells[cells.eligible == True]  # noqa: E712
    picks = []
    for L in LAYERS:
        s = el[el.L == L].sort_values("kstar")
        if s.empty:
            continue
        ks = sorted(set([int(s.kstar.min()), int(s.kstar.max())]))
        if len(s) >= 3:
            ks = sorted(set(ks + [int(s.kstar.iloc[len(s) // 2])]))
        picks += [(L, k) for k in ks]
    return picks


def fig4(cells, raw, dstar, out):
    picks = pick_representative(cells)
    if not picks:
        return []
    ncol = min(5, len(picks))
    nrow = math.ceil(len(picks) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 0.6, 2.4 * nrow), squeeze=False, sharey=True)
    for ax in axes.flat[len(picks):]:
        ax.set_visible(False)
    for ax, (L, k) in zip(axes.flat, picks):
        runs = [r for r in raw.values() if r["config"]["cond"] == "latent" and r["config"]["L"] == L
                and r["config"]["kstar"] == k and r["converged"]]
        js = list(range(1, k + 1))
        frac = {o: [] for o in ("B", "A", "other")}
        for j in js:
            tot = {o: sum(r["isr_outcomes"][str(j)][o] for r in runs) for o in frac}
            n = sum(tot.values())
            for o in frac:
                frac[o].append(tot[o] / n)
        bottom = np.zeros(len(js))
        for o, col, lab in [("B", BLUE, "f^k(x_B): load-bearing"), ("A", ORANGE, "f^k(x_A): bypassed"), ("other", NEUTRAL, "other")]:
            ax.bar(js, frac[o], bottom=bottom, color=col, width=0.72, edgecolor=SURFACE, linewidth=1, label=lab)
            bottom += np.array(frac[o])
        ax.set_xticks(js)
        ax.set_xlim(0.4, max(k, 4) + 0.6)
        ax.set_title(f"L={L}, k*={k} (gap {k - dstar[L]:+d})", loc="left", fontsize=9)
        ax.set_xlabel("patched thought j")
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction of pairs")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.suptitle("Interchange outcomes by patched thought index (converged seeds pooled)", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_isr_by_thought.png"))
    plt.close(fig)
    return picks


def fig5(lat, raw, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    specs = [("attn_x_EOT_max_layers", "(a) attention EOT → x\n(max over layers, mean over heads)"),
             ("attn_x_later_thoughts_max_layers", "(b) attention t_1..t_{k*−1} → x, averaged\n(positions computing thoughts 2..k*; max over layers)")]
    for ax, (col, xl) in zip(axes, specs):
        if lat.empty or col not in lat:
            continue
        s = lat.dropna(subset=[col])
        for grp, colr, lab, mk in [(s[s.gap <= 0], ORANGE, "gap ≤ 0", "s"), (s[s.gap >= 1], BLUE, "gap ≥ 1", "o")]:
            ax.scatter(grp[col], grp.isr_first, s=30, color=colr, marker=mk, edgecolor=SURFACE, linewidth=1, label=lab)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("ISR_first (one point per run)")
    axes[0].legend(frameon=False, fontsize=8)
    # (c) per thought: ISR_j vs attention from the position that consumes thought j (holds t_j, computes t_{j+1})
    xs, ys, gs = [], [], []
    names = set(lat.name) if not lat.empty else set()
    for r in raw.values():
        if r["name"] not in names:
            continue
        k = r["config"]["kstar"]
        att = r["attn_to_x"]
        nl = len(att)
        g = int(lat[lat.name == r["name"]].gap.iloc[0])
        for j in range(1, k):
            xs.append(max(att[str(l)][f"t{j}"] for l in range(1, nl + 1)))
            ys.append(r["isr"][str(j)])
            gs.append(g)
    xs, ys, gs = np.array(xs), np.array(ys), np.array(gs)
    ax = axes[2]
    if len(xs):
        for m, colr, lab, mk in [(gs <= 0, ORANGE, "gap ≤ 0", "s"), (gs >= 1, BLUE, "gap ≥ 1", "o")]:
            ax.scatter(xs[m], ys[m], s=22, color=colr, marker=mk, edgecolor=SURFACE, linewidth=0.8, label=lab)
        r_ = np.corrcoef(xs, ys)[0, 1]
        ax.text(0.98, 0.5, f"Pearson r = {r_:.2f}\nn = {len(xs)} (run, j < k*) pairs", transform=ax.transAxes,
                ha="right", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("(c) per thought j: attention from the position\nholding t_j (which computes t_{j+1}) → x, max over layers")
    ax.set_title("ISR_j on the y-axis", loc="left", fontsize=8.5, fontweight="normal", color=INK2)
    for a_ in axes:
        a_.grid(color=GRID, linewidth=0.6)
        a_.set_axisbelow(True)
    fig.suptitle("Attention to the start token x vs. interchange success (converged runs in eligible cells)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_attn_vs_isr.png"))
    plt.close(fig)
    return {"per_thought_pearson_r": float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else None, "n_pairs": int(len(xs))}



# ------------------------------------------------------------------ exploratory (not preregistered)
def exploratory(df, cells, dstar, figdir):
    out = {}
    lat = df[df.cond == "latent"].copy()
    lat["gap"] = lat.kstar - lat.L.map(dstar)
    conv = lat[lat.converged]
    # bimodality of ISR_first across converged runs
    v = conv.isr_first
    out["isr_first_run_distribution"] = {"n": int(len(v)), "lt_0.1": int((v < 0.1).sum()), "gt_0.9": int((v > 0.9).sum()),
                                         "between": int(((v >= 0.1) & (v <= 0.9)).sum())}
    # decisions re-run with alternative D* definitions
    base = df[df.cond == "baseline"].groupby(["L", "kstar"]).acc
    alts = {"prereg(mean>=0.95)": dstar}
    for name, agg, thr in [("mean>=0.90", "mean", 0.90), ("median>=0.95", "median", 0.95), ("min>=0.95", "min", 0.95),
                           ("mean>=0.94", "mean", 0.94)]:
        t = getattr(base, agg)().reset_index()
        alts[name] = {L: int(max(t[(t.L == L) & (t.acc >= thr)].kstar, default=0)) for L in LAYERS}
    sens = {}
    for name, ds in alts.items():
        c = cells.copy()
        c["gap"] = c.kstar - c.L.map(ds)
        d = decide(c)
        sens[name] = {"Dstar": ds, **{k: (d[k]["status"], d[k].get("n_meeting"), d[k].get("n_cells")) for k in ("P1", "P2", "F1", "F2")}}
    out["Dstar_sensitivity"] = sens
    # per-thought view: does *any* thought carry the chain? (ISR_max)
    rows = []
    for (L, k), g in conv.groupby(["L", "kstar"]):
        if len(g) < 2:
            continue
        rows.append({"L": L, "kstar": k, "gap": k - dstar[L], "isr_max_cell": g.isr_max.mean(),
                     "frac_runs_any_load_bearing": float((g.isr_max > 0.7).mean()),
                     "n_load_bearing_mean": g.n_load_bearing.mean()})
    pm = pd.DataFrame(rows)
    if not pm.empty:
        lo, hi = pm[pm.gap <= 0], pm[pm.gap >= 1]
        out["isr_max_rules"] = {
            "gap<=0: cells with ISR_max<0.3": f"{int((lo.isr_max_cell < 0.3).sum())}/{len(lo)}",
            "gap<=0: cells with ISR_max>0.7": f"{int((lo.isr_max_cell > 0.7).sum())}/{len(lo)}",
            "gap>=1: cells with ISR_max>0.7": f"{int((hi.isr_max_cell > 0.7).sum())}/{len(hi)}",
            "gap>=1: cells with ISR_max<0.3": f"{int((hi.isr_max_cell < 0.3).sum())}/{len(hi)}",
            "runs gap>=1 with ISR_max>0.7": f"{int((conv[conv.gap >= 1].isr_max > 0.7).sum())}/{int((conv.gap >= 1).sum())}",
            "runs gap<=0 with ISR_max>0.7": f"{int((conv[conv.gap <= 0].isr_max > 0.7).sum())}/{int((conv.gap <= 0).sum())}",
        }
        out["isr_max_by_gap"] = {int(g): {"runs": int(len(s)), "mean_isr_max": float(s.isr_max.mean()),
                                          "frac_isr_max>0.7": float((s.isr_max > 0.7).mean()),
                                          "mean_isr_first": float(s.isr_first.mean()),
                                          "mean_n_load_bearing": float(s.n_load_bearing.mean())}
                                 for g, s in conv.groupby("gap")}
        pm.to_csv(os.path.join(os.path.dirname(figdir), "exploratory_isr_max_cells.csv"), index=False)
    # probe vs ISR for thought 1
    out["probe_vs_isr_thought1"] = {
        "runs_probe_f1_gt_0.8_and_isr1_lt_0.1": int(((conv.probe_t1_hop1 > 0.8) & (conv.isr_first < 0.1)).sum()),
        "runs_probe_f1_gt_0.8": int((conv.probe_t1_hop1 > 0.8).sum()), "n": int(len(conv))}
    # seed effect
    out["isr_first_by_seed"] = {int(sd): float(g.isr_first.mean()) for sd, g in conv.groupby("seed")}
    out["isr_first_by_seed_gap_ge1"] = {int(sd): float(g.isr_first.mean()) for sd, g in conv[conv.gap >= 1].groupby("seed")}

    # fig 6: ISR_first vs ISR_max against gap
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    rng = np.random.default_rng(2)
    elig = cells[cells.eligible == True][["L", "kstar"]]  # noqa: E712
    cc = conv.merge(elig, on=["L", "kstar"])
    for ax, col, title in [(axes[0], "isr_first", "ISR at thought 1 (preregistered)"),
                           (axes[1], "isr_max", "max over thoughts j of ISR_j (exploratory)")]:
        for L in LAYERS:
            s_ = cc[cc.L == L]
            if s_.empty:
                continue
            ax.scatter(s_.gap + rng.uniform(-0.18, 0.18, len(s_)), s_[col], s=30, marker=L_MARKERS[L], color=L_COLORS[L],
                       edgecolor=SURFACE, linewidth=1, label=f"L = {L}")
        ax.axvline(0.5, color=ORANGE, linewidth=1.5, zorder=0)
        for t in (THR_LO, THR_HI):
            ax.axhline(t, color=GRID, linewidth=1, zorder=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("gap = k* − D*(L)")
        ax.set_ylim(-0.04, 1.06)
    axes[0].set_ylabel("ISR (one point per converged run)")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Exploratory: the first thought vs. the most load-bearing thought", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig6_exploratory_isr_max_vs_gap.png"))
    plt.close(fig)

    # fig 7: probe vs ISR (thought 1)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.scatter(conv.probe_t1_hop1, conv.isr_first, s=30, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.set_xlabel("linear probe accuracy: thought 1 → f(x)")
    ax.set_ylabel("ISR_first (causal)")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Exploratory: decodable ≠ used (thought 1, converged runs)", loc="left")
    fig.savefig(os.path.join(figdir, "fig7_exploratory_probe_vs_isr.png"))
    plt.close(fig)
    return out


# ------------------------------------------------------------------ main
def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            if isinstance(v, float):
                cells.append("" if math.isnan(v) else (fmt.get(c, "{:.3f}").format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "results", "runs"))
    p.add_argument("--out", default=os.path.join(ROOT, "results"))
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    df, raw = load_runs(a.runs)
    df = df.sort_values(["cond", "L", "kstar", "seed"])
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    cells, dstar, nonmono = cell_tables(df)
    cells.to_csv(os.path.join(a.out, "cells.csv"), index=False)
    dec = decide(cells)
    logit, lat = logistic_analysis(df, cells, a.boot)
    dec["P3"] = {k: v for k, v in logit.items() if k not in ("boot_a_b", "boot4")}
    fig1(cells, figdir)
    fig2(cells, dstar, figdir)
    fig3(lat, logit, figdir)
    picks = fig4(cells, raw, dstar, figdir)
    fig5_stats = fig5(lat, raw, figdir)

    n_runs = {c: int((df.cond == c).sum()) for c in ("baseline", "latent")}
    analysis = {"n_runs": n_runs, "Dstar": dstar, "Dstar_nonmonotone": nonmono, "decisions": dec,
                "fig4_cells": picks,
                "non_converged_latent": df[(df.cond == "latent") & ~df.converged][["name", "acc", "steps", "reached_final_stage"]].to_dict("records"),
                "identity_patch_maxdiff_max": float(df.identity_patch_maxdiff.max()) if "identity_patch_maxdiff" in df else None,
                "torch_versions": sorted(df.torch.unique().tolist())}
    json.dump(analysis, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=float)

    md = [f"# Analysis (auto-generated)\n\nRuns: {n_runs}\n",
          "## D*(L)\n", "| L | D*(L) | non-monotone |\n|---|---|---|"]
    md += [f"| {L} | {dstar[L]} | {nonmono[L]} |" for L in LAYERS]
    md.append("\n## Cells\n")
    cols = ["L", "kstar", "gap", "base_acc_mean", "base_acc_min", "base_acc_max", "lat_acc_mean", "lat_acc_min",
            "lat_acc_max", "n_converged", "eligible", "isr_first_cell", "isr_first_min", "isr_first_max",
            "isr_mean_cell", "chance"]
    md.append(md_table(cells, [c for c in cols if c in cells]))
    md.append("\n## Decisions\n")
    for k in ("P1", "P2", "F1", "F2"):
        md.append(f"- **{k}**: {json.dumps(dec[k])}")
    md.append(f"- **P3**: {json.dumps(dec['P3'], default=float)}")
    md.append(f"- **H1 falsified**: {dec['H1_falsified']}")
    # ---------------- exploratory (not part of any preregistered decision rule)
    lat_c = df[(df.cond == "latent") & df.converged]
    ex = []
    for (L, k), g in lat_c.groupby(["L", "kstar"]):
        row = {"L": L, "kstar": k, "gap": k - dstar[L], "n_conv": len(g)}
        for j in range(1, 7):
            row[f"ISR_j{j}"] = g[f"isr_j{j}"].mean() if j <= k else float("nan")
        row["ISR_last"] = g[f"isr_j{k}"].mean()
        row["bypass_first"] = g["bypass_j1"].mean()
        row["mean_abl_drop_first"] = g["abl_mean_drop_j1"].mean()
        row["mean_abl_drop_last"] = g[f"abl_mean_drop_j{k}"].mean()
        row["probe_t1_hop1"] = g["probe_t1_hop1"].mean()
        row["probe_tk_hopk"] = g[f"probe_t{k}_hopk"].mean()
        row["attn_EOT_x_max"] = g["attn_x_EOT_max_layers"].mean()
        row["isr_first_both_correct"] = g["isr_first_both_correct"].mean()
        ex.append(row)
    ex = pd.DataFrame(ex)
    if not ex.empty:
        ex.to_csv(os.path.join(a.out, "exploratory_cells.csv"), index=False)
        md.append("\n## Exploratory per-cell table (converged seeds only; not used in decisions)\n")
        md.append(md_table(ex, list(ex.columns), {c: "{:.2f}" for c in ex.columns}))
        # per-run listing
        md.append("\n## All latent runs\n")
        lr = df[df.cond == "latent"].copy()
        lr["gap"] = lr.kstar - lr.L.map(dstar)
        md.append(md_table(lr, ["name", "gap", "acc", "converged", "steps", "reached_final_stage", "isr_first", "isr_mean"]))
        md.append("\n## All baseline runs\n")
        md.append(md_table(df[df.cond == "baseline"], ["name", "acc", "chance", "steps", "reached_final_stage"]))
    expl = exploratory(df, cells, dstar, figdir)
    expl["attn_vs_isr_per_thought"] = fig5_stats
    analysis["exploratory"] = expl
    json.dump(analysis, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=float)
    md.append("\n## Exploratory: robustness and per-thought analyses (not preregistered)\n")
    md.append("```\n" + json.dumps(expl, indent=1, default=float) + "\n```")
    open(os.path.join(a.out, "analysis.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
