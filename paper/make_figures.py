"""Figures for the paper, drawn from the R4 runs with the preregistered analysis code.

python paper/make_figures.py   ->  paper/figures/fig1_cells.pdf, fig2_switch.pdf
Nothing here computes a new statistic: shares and zones come from src/analyze_r4.py.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import analyze_r4 as R4  # noqa: E402

A = R4.A
OUT = os.path.join(HERE, "figures")
BLUE = "#2a78d6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42})


def load():
    df, _ = R4.load(os.path.join(R4.ROOT, "results_r4", "runs"))
    df = R4.in_cells(df)
    return df, R4.cell_baseline(df)


def fig_cells(df, base):
    old = R4.cell_shares(R4.label(df, base, point="snapshot", yard="b_snap_mean"))
    new = R4.cell_shares(R4.label(df, base))
    m = old.merge(new, on=["L", "kstar"], suffixes=("_old", "_new"))
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ef = R4.E_FLOOR
    left = ef * 0.3                      # room for the labels of cells drawn at the floor
    ax.axvspan(left, 1 - R4.P_MIN, color=R4.ZONE_BG["P"], zorder=0)
    ax.axvspan(1 - R4.P_MIN, 1 - R4.N_MIN, color=R4.ZONE_BG["N"], zorder=0)
    ax.text(left * 1.1, 1.10, "zone P: b ≥ 0.999", color=A.INK2, fontsize=7)
    ax.text((1 - R4.P_MIN) * 1.08, 1.10, "zone N", color=A.INK2, fontsize=7)
    ax.text((1 - R4.N_MIN) * 1.08, 1.10, "zone B: b < 0.99", color=A.INK2, fontsize=7)
    labels = {}
    for _, r in m.iterrows():
        x0, x1 = max(1 - r.b_old, ef), max(1 - r.b_new, ef)
        ax.annotate("", (x1, r.share_used_new), (x0, r.share_used_old),
                    arrowprops=dict(arrowstyle="->", color=A.INK2, lw=0.7, alpha=0.55), zorder=2)
        ax.scatter(x0, r.share_used_old, s=28, facecolor=A.SURFACE, edgecolor=A.INK2, linewidth=1.0, zorder=3)
        ax.scatter(x1, r.share_used_new, s=34, color=BLUE, edgecolor=A.SURFACE, linewidth=0.8, zorder=4)
        labels.setdefault((round(x1, 9), round(r.share_used_new, 9)), []).append(f"L{int(r.L)}k{int(r.kstar)}")
    for (x1, y1), names in labels.items():
        at_floor = x1 <= ef * 1.0001     # a column of cells at the floor: label to the left, one per row
        ax.annotate(", ".join(names), (x1, y1), xytext=(-5, 0) if at_floor else (4, 3), textcoords="offset points",
                    fontsize=6.5, color=A.INK2, ha="right" if at_floor else "left",
                    va="center" if at_floor else "baseline")
    ax.scatter([], [], s=28, facecolor=A.SURFACE, edgecolor=A.INK2, label="baselines stopped at 0.95 (R1–R3 protocol)")
    ax.scatter([], [], s=34, color=BLUE, label="fixed budget (+3,000 steps, decayed LR)")
    ax.set_xscale("log")
    ax.set_xlim(left, 0.12)
    ax.set_ylim(-0.04, 1.16)
    ax.set_xlabel("cell baseline error 1 − b  (log scale; values ≤ 10⁻⁴ drawn at 10⁻⁴)")
    ax.set_ylabel("share of latent runs\nusing a thought (ISR_any > 0.7)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_cells.pdf"))
    fig.savefig(os.path.join(OUT, "fig1_cells.png"), dpi=200)
    plt.close(fig)


def fig_switch(df):
    both = df[(df.cond == "latent") & df.converged.astype(bool) & df.snap_converged.astype(bool)]
    fin = df[(df.cond == "latent") & df.converged.astype(bool)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [1.05, 1]})
    rng = np.random.default_rng(3)
    for L in R4.LAYERS:
        s = both[both.L == L]
        j = rng.uniform(-0.012, 0.012, (2, len(s)))
        a.scatter(s.snap_isr_max + j[0], s.isr_max + j[1], s=14, marker=A.L_MARKERS[L], color=A.L_COLORS[L],
                  edgecolor=A.SURFACE, linewidth=0.5, label=f"L = {L}", zorder=3)
    for t in (R4.LO, R4.HI):
        a.axhline(t, color=A.GRID, lw=0.8, zorder=1)
        a.axvline(t, color=A.GRID, lw=0.8, zorder=1)
    a.plot([0, 1], [0, 1], color=A.GRID, lw=0.8, ls="--", zorder=1)
    a.set_xlim(-0.05, 1.05)
    a.set_ylim(-0.05, 1.05)
    a.set_xlabel("ISR_any at end of curriculum")
    a.set_ylabel("ISR_any after 3,000 more steps")
    a.set_title("(a) each run before vs after extra training", loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.2, ncol=2, columnspacing=0.8)
    bins = np.linspace(0, 1, 21)
    b.hist(fin.isr_max, bins=bins, color=BLUE, edgecolor=A.SURFACE, linewidth=0.8)
    for t in (R4.LO, R4.HI):
        b.axvline(t, color=A.INK2, lw=0.7, ls=":")
    b.set_xlabel("ISR_any after extra training")
    b.set_ylabel("latent runs")
    b.set_title(f"(b) distribution over all {len(fin)} latent runs", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "fig2_switch.pdf"))
    fig.savefig(os.path.join(OUT, "fig2_switch.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df, base = load()
    fig_cells(df, base)
    fig_switch(df)
    print("wrote", sorted(os.listdir(OUT)))
