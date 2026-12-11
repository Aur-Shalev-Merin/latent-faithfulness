"""Figures for the paper, drawn from the R4 and R5 runs with the preregistered analysis code.

python paper/make_figures.py   ->  paper/figures/fig1_cells.pdf, fig2_switch.pdf, fig3_r5.pdf
Nothing here computes a new statistic: shares and zones come from src/analyze_r4.py and
src/analyze_r5.py; fig 3 only tallies the per-run records that those scripts read.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import analyze_r4 as R4  # noqa: E402
import analyze_r5 as A5  # noqa: E402
import grid_r5 as G5  # noqa: E402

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


def fig_r5():
    root, r4 = os.path.join(R4.ROOT, "results_r5"), os.path.join(R4.ROOT, "results_r4")
    runs4 = A5.r4_runs(r4)
    arm = {a: A5.load_runs(os.path.join(root, a, "runs")) for a in ("A", "D", "E")}
    cross = A5.load_runs(os.path.join(root, "F_cross_r4"))
    uses = lambda r: r["converged"] and A5.isr_any(r["isr"]) > A5.USE      # noqa: E731
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.35), gridspec_kw={"width_ratios": [1.35, 1, 0.85]})

    # (a) share using a thought: from scratch vs warm start (arm D), and zone-B cells (arm E)
    names, scratch, warm, hard = [], [], [], []
    for L, k in G5.A_CELLS:
        rs = [r for r in arm["D"].values() if (r["config"]["L"], r["config"]["kstar"]) == (L, k)]
        names.append(f"L{L}k{k}")
        scratch.append(np.mean([uses(runs4[(L, k, "latent", r["config"]["seed"])]) for r in rs]))
        warm.append(np.mean([uses(r) for r in rs]))
    for L, k in G5.E_CELLS:
        rs = [r for r in arm["E"].values() if (r["config"]["L"], r["config"]["kstar"], r["config"]["cond"]) == (L, k, "latent")]
        names.append(f"L{L}k{k}")
        hard.append(np.mean([uses(r) for r in rs]))
    x = np.arange(3)
    a.bar(x - 0.19, scratch, 0.36, color=A.SURFACE, edgecolor=A.INK2, linewidth=0.9, label="from scratch (R4, same seeds)")
    a.bar(x + 0.19, warm, 0.36, color=BLUE, label="warm start from solved\nno-thought model")
    a.bar(np.arange(3, 6), hard, 0.5, color=A.INK2, label="zone B (no-thought fails)")
    a.axvline(2.6, color=A.GRID, lw=0.8)
    a.set_xticks(range(6))
    a.set_xticklabels(names, rotation=0, fontsize=6.5)
    a.set_ylim(0, 1.72)
    a.set_yticks([0, 0.5, 1])
    a.set_ylabel("share using a thought")
    a.set_title("(a) who uses a thought", loc="left")
    a.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.2, borderaxespad=0.2)

    # (b) when: share of eventual users already using a thought at the end of each stage
    def curve(rs, K):
        rs = [r for r in rs if r["config"]["kstar"] == K and uses(r)]
        return [np.mean([any(e.get("stage_kmax") == s and "isr" in e and A5.isr_any(e["isr"]) > A5.USE
                             for e in r["curriculum_log"]) for r in rs]) for s in range(1, K + 1)], len(rs)
    lat_e = [r for r in arm["E"].values() if r["config"]["cond"] == "latent"]
    for rs, K, lab, col, mk in ((list(arm["A"].values()), 3, "zone P, k*=3", BLUE, "o"),
                                (list(arm["A"].values()), 4, "zone P, k*=4", BLUE, "s"),
                                (lat_e, 3, "zone B, k*=3", A.INK2, "o"),
                                (lat_e, 4, "zone B, k*=4", A.INK2, "s")):
        y, n = curve(rs, K)
        b.plot(range(1, K + 1), y, marker=mk, ms=3.5, lw=1.1, color=col, ls="-" if K == 3 else "--",
               label=f"{lab} (n={n})")
    b.set_xticks([1, 2, 3, 4])
    b.set_xlabel("curriculum stage (hops)")
    b.set_ylabel("share of eventual users\nalready using a thought")
    b.set_ylim(-0.04, 1.55)
    b.set_yticks([0, 0.5, 1])
    b.set_title("(b) when use appears", loc="left")
    b.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)

    # (c) what: the node a used thought is read as (arm F, 110 R4 users)
    M = np.zeros((4, 4))
    for r in cross.values():
        r4r = runs4[(r["config"]["L"], r["config"]["kstar"], "latent", r["config"]["seed"])]
        if uses(r4r):
            j = A5.j_star(r4r["isr"])
            m = r["isr_cross"][str(j)]["m_hat"]
            M[j - 1, m] += 1
    c.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.15, origin="upper")
    for i in range(4):
        for m in range(4):
            if M[i, m]:
                c.text(m, i, int(M[i, m]), ha="center", va="center", fontsize=6.5,
                       color="white" if M[i, m] > M.max() * 0.5 else A.INK2)
    c.set_xticks(range(4))
    c.set_xticklabels(["0\n(start)", "1", "2", "3"], fontsize=6.5)
    c.set_yticks(range(4))
    c.set_yticklabels(["1", "2", "3", "4"], fontsize=6.5)
    c.set_xlabel(r"read as node $f^{m}(x)$")
    c.set_ylabel("most-used thought j*")
    c.set_title("(c) what it holds", loc="left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig3_r5.pdf"))
    fig.savefig(os.path.join(OUT, "fig3_r5.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df, base = load()
    fig_cells(df, base)
    fig_switch(df)
    fig_r5()
    print("wrote", sorted(os.listdir(OUT)))
