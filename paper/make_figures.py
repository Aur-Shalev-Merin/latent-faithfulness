"""Figures for the paper, drawn from the runs with the preregistered analysis code (fig_gpt2 also uses the
added round 11 analysis, results_r11/posthoc_r11.json).

python paper/make_figures.py   ->  paper/figures/fig_start.pdf, fig0_setup.pdf, fig1_cells.pdf, fig2_switch.pdf,
                                   fig3_r5.pdf, fig_gpt2.pdf, fig_r14.pdf, fig_history.pdf
Nothing here computes a new statistic: shares and zones come from src/analyze_r4.py and
src/analyze_r5.py; fig 3 only tallies the per-run records that those scripts read.
"""
import glob
import json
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


def fig_setup():
    """Schematic of the task and the swap test (no data)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.5, 1.55))
    ax.set_xlim(0, 12.75)
    ax.set_ylim(-0.3, 2.15)
    ax.axis("off")
    LIGHT, THOUGHT = "#eef1f5", "#d6e6fa"

    def box(x, y, w, text, fc=LIGHT, ec=A.INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y - 0.22), w, 0.44, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=7.5,
                fontweight="bold" if bold else "normal", color=A.INK2)

    def arrow(x0, y0, x1, y1, color=A.INK2, lw=0.8, mutation_scale=7):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=mutation_scale,
                                     lw=lw, color=color))

    rows = {"A": 1.45, "B": 0.05}
    th_x = [5.45, 6.45, 7.45]
    for name, y in rows.items():
        ax.text(0.0, y, f"input {name}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=A.INK2)
        box(1.0, y, 1.85, "f(0)  f(1)  …  f(9)")
        box(2.95, y, 0.45, "Q")
        box(3.5, y, 0.6, f"x$_{name}$")
        box(4.2, y, 0.45, "k")
        for i, x in enumerate(th_x):
            box(x, y, 0.62, f"t$_{i + 1}$", fc=THOUGHT, ec=BLUE)
            if i:
                arrow(th_x[i - 1] + 0.62, y, x, y)
        arrow(4.65, y, th_x[0], y)
        box(8.45, y, 0.62, "end")
        arrow(th_x[-1] + 0.62, y, 8.45, y)
        arrow(9.07, y, 9.45, y)
    ax.text(9.55, rows["B"], r"answer $f^{k}(x_B)$", ha="left", va="center", fontsize=7.5, color=A.INK2)
    ax.text(9.55, rows["A"] + 0.2, r"$f^{k}(x_B)$: the thought is used", ha="left", va="center",
            fontsize=7.5, color=BLUE)
    ax.text(9.55, rows["A"] - 0.2, r"$f^{k}(x_A)$: the thought is bypassed", ha="left", va="center",
            fontsize=7.5, color=A.INK2)
    # the swap: B's thought 2 replaces A's thought 2
    x2 = th_x[1] + 0.31
    arrow(x2, rows["B"] + 0.25, x2, rows["A"] - 0.25, color=BLUE, lw=1.4, mutation_scale=10)
    ax.text(x2 + 0.1, (rows["A"] + rows["B"]) / 2, "swap", ha="left", va="center", fontsize=7.5,
            color=BLUE, fontweight="bold")
    ax.text((1.0 + 4.65) / 2, 1.95, "prompt", ha="center", va="center", fontsize=7.5, color=A.INK2)
    ax.text((th_x[0] + th_x[-1] + 0.62) / 2, 1.95, "latent thoughts", ha="center", va="center",
            fontsize=7.5, color=BLUE)
    ax.text(8.76, 1.95, "answer", ha="center", va="center", fontsize=7.5, color=A.INK2)
    fig.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT, "fig0_setup.pdf"))
    fig.savefig(os.path.join(OUT, "fig0_setup.png"), dpi=200)
    plt.close(fig)


def fig_cells(df, base):
    old = R4.cell_shares(R4.label(df, base, point="snapshot", yard="b_snap_mean"))
    new = R4.cell_shares(R4.label(df, base))
    m = old.merge(new, on=["L", "kstar"], suffixes=("_old", "_new"))
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ef = R4.E_FLOOR
    left = ef * 0.3                      # room for the labels of cells drawn at the floor
    ax.axvspan(left, 1 - R4.P_MIN, color=R4.ZONE_BG["P"], zorder=0)
    ax.axvspan(1 - R4.P_MIN, 1 - R4.N_MIN, color=R4.ZONE_BG["N"], zorder=0)
    ax.text(left * 1.1, 1.10, "solved: b ≥ 0.999", color=A.INK2, fontsize=7)
    ax.text((1 - R4.P_MIN) * 1.08, 1.10, "nearly solved", color=A.INK2, fontsize=7)
    ax.text((1 - R4.N_MIN) * 1.08, 1.10, "unsolved: b < 0.99", color=A.INK2, fontsize=7)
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
        ax.annotate(", ".join(names), (x1, y1), xytext=(-5, 0) if at_floor else (2, -11) if "L5k4" in names else (-3, 6), textcoords="offset points",
                    fontsize=7, color=A.INK2, ha="right" if at_floor else "left",
                    va="center" if at_floor else "baseline")
    ax.scatter([], [], s=28, facecolor=A.SURFACE, edgecolor=A.INK2, label="no-thought models stopped at 0.95 (the old way)")
    ax.scatter([], [], s=34, color=BLUE, label="fully trained (3,000 more steps)")
    ax.set_xscale("log")
    ax.set_xlim(left, 0.12)
    ax.set_ylim(-0.04, 1.16)
    ax.set_xlabel("error of the no-thought models, 1 − b  (log scale; values ≤ 10⁻⁴ drawn at 10⁻⁴)")
    ax.set_ylabel("share of thought models\nusing a thought")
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
    a.set_xlabel("swap score at end of curriculum")
    a.set_ylabel("swap score after 3,000 more steps")
    a.set_title("(a) each run before vs after extra training", loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.2, ncol=2, columnspacing=0.8)
    bins = np.linspace(0, 1, 21)
    b.hist(fin.isr_max, bins=bins, color=BLUE, edgecolor=A.SURFACE, linewidth=0.8)
    for t in (R4.LO, R4.HI):
        b.axvline(t, color=A.INK2, lw=0.7, ls=":")
    b.set_xlabel("swap score after extra training")
    b.set_ylabel("thought models")
    b.set_title(f"(b) all {len(fin)} thought models", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "fig2_switch.pdf"))
    fig.savefig(os.path.join(OUT, "fig2_switch.png"), dpi=200)
    plt.close(fig)


def start_counts():
    """Users among the same 36 seeds (L4k3, L6k3, L6k4; seeds 400-411) by how they were trained, and the unsolved
    settings of R5 arm E. Tallies of the per-run records read by analyze_r5.py and analyze_r6.py, and of the
    per-seed status tables that analyze_r7.py, analyze_r8.py and analyze_r9.py write (results_r7/analysis_r7.json,
    results_r8/analysis_r8.json, results_r9/analysis_r9.json)."""
    import json
    root, r4 = os.path.join(R4.ROOT, "results_r5"), os.path.join(R4.ROOT, "results_r4")
    runs4 = A5.r4_runs(r4)
    D = A5.load_runs(os.path.join(root, "D", "runs"))
    E = A5.load_runs(os.path.join(root, "E", "runs"))
    r6 = {a: A5.load_runs(os.path.join(R4.ROOT, "results_r6", a, "runs")) for a in ("G2", "H")}
    uses = lambda r: r["converged"] and A5.isr_any(r["isr"]) > A5.USE      # noqa: E731
    seeds = [(r["config"]["L"], r["config"]["kstar"], r["config"]["seed"]) for r in D.values()]
    out = {"warm": [uses(r) for r in D.values()],
           "scratch": [uses(runs4[(L, k, "latent", s)]) for L, k, s in seeds],
           "control": [uses(r) for r in r6["H"].values()],
           "forced": [uses(r) for r in r6["G2"].values()],
           "unsolved": [uses(r) for r in E.values() if r["config"]["cond"] == "latent"]}
    rows7 = json.load(open(os.path.join(R4.ROOT, "results_r7", "analysis_r7.json")))["runs"]
    for key, col in (("nocur", "I"), ("mixed_direct", "JD2"), ("mixed_scratch", "JS2"), ("mixed_thought", "JT2")):
        out[key] = [x[col] == "use" for x in rows7]
    assert sum(out["scratch"]) == sum(x["R4"] == "use" for x in rows7)
    a8 = json.load(open(os.path.join(R4.ROOT, "results_r8", "analysis_r8.json")))
    out["mix"] = [x["M"] == "use" for x in a8["runs_M"]]
    out["unsolved_nocur"] = [x["K"] == "use" for x in a8["runs_K"]]
    assert sum(x["R4"] == "use" for x in a8["runs_M"]) == sum(out["scratch"])
    a9 = json.load(open(os.path.join(R4.ROOT, "results_r9", "analysis_r9.json")))
    out["more_with"] = [x["R4"] == "use" for x in a9["runs"]]
    out["more_without"] = [x["N"] == "use" for x in a9["runs"]]
    a10 = json.load(open(os.path.join(R4.ROOT, "results_r10", "analysis_r10.json")))
    for key, col in (("coconut", "C"), ("coconut_warm", "CD"), ("warm_nocur", "ID")):
        out[key] = [x[col] == "use" for x in a10["runs_36"]]
    assert sum(x["R4"] == "use" for x in a10["runs_36"]) == sum(out["scratch"])
    out["more_coconut"] = [x["C9"] == "use" for x in a10["runs_80"]]
    assert [x["R4"] == "use" for x in a10["runs_80"]] == out["more_with"]
    return out


def fig_start():
    c = start_counts()
    LIGHT, MID = "#a9cbf2", "#6fa6e6"
    COCO, COCO_L = "#d9963c", "#efc98f"
    rows = [("from scratch, without the hop curriculum", c["nocur"], "#c9ced6", False),
            ("from the solving no-thought model, without a curriculum", c["warm_nocur"], "#c9ced6", False),
            ("from scratch, 1 to $k$ hops mixed, without stages", c["mix"], "#c9ced6", False),
            ("Coconut's curriculum, from the solving no-thought model", c["coconut_warm"], COCO_L, False),
            ("Coconut's curriculum, from scratch", c["coconut"], COCO, False),
            ("from a no-thought model that already solves the task", c["warm"], LIGHT, False),
            ("the same, then both routes trained", c["mixed_direct"], LIGHT, True),
            ("from scratch", c["scratch"], MID, False),
            ("from scratch, then restarted (control)", c["control"], MID, False),
            ("from scratch, both routes trained", c["mixed_scratch"], MID, True),
            ("with the thought route forced, then both routes trained", c["mixed_thought"], BLUE, True),
            ("with the thought route forced, then released", c["forced"], BLUE, False),
            ("from scratch (round 4, 80 runs)", c["more_with"], MID, False),
            ("Coconut's curriculum, from scratch (round 10, 80 runs)", c["more_coconut"], COCO, False),
            ("from scratch, without the curriculum (round 9, 80 runs)", c["more_without"], "#c9ced6", False),
            ("from scratch (round 5, 30 runs)", c["unsolved"], A.INK2, False),
            ("from scratch, without the curriculum (round 8, 36 runs)", c["unsolved_nocur"], "#8a929c", False)]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13.15, 14.15, 15.15, 17.3, 18.3])
    for yi, (lab, v, col, hatch) in zip(y, rows):
        ax.barh(yi, np.mean(v), 0.62, color=col, edgecolor="white" if hatch else "none",
                hatch="////" if hatch else None, linewidth=0)
        ax.text(np.mean(v) + 0.015, yi, f"{sum(v)} of {len(v)}", va="center", ha="left", fontsize=7.5, color=A.INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_ylim(18.8, -1.05)
    ax.axhline(11.7, color=A.GRID, lw=0.8)
    ax.axhline(15.85, color=A.GRID, lw=0.8)
    ax.set_xlim(0, 1.16)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("share of thought models whose answer depends on a thought")
    ax.text(-0.01, -0.8, "the same 36 seeds, trained:", ha="right", va="center", fontsize=7, color=A.INK2,
            transform=ax.get_yaxis_transform(), fontweight="bold")
    ax.text(-0.01, 12.25, "four more settings that do not need them:", ha="right", va="center", fontsize=7, color=A.INK2,
            transform=ax.get_yaxis_transform(), fontweight="bold")
    ax.text(-0.01, 16.4, "settings that need thoughts:", ha="right", va="center", fontsize=7, color=A.INK2,
            transform=ax.get_yaxis_transform(), fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#9aa3ae", edgecolor="white", hatch="////", linewidth=0,
                             label="both routes trained first\n(round 7)"),
                       Patch(facecolor=COCO, linewidth=0,
                             label="Coconut's curriculum\n(round 10)")],
              loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=6.5, handlelength=1.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=A.GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_start.pdf"))
    fig.savefig(os.path.join(OUT, "fig_start.png"), dpi=200)
    plt.close(fig)


def fig_r5():
    root, r4 = os.path.join(R4.ROOT, "results_r5"), os.path.join(R4.ROOT, "results_r4")
    runs4 = A5.r4_runs(r4)
    arm = {a: A5.load_runs(os.path.join(root, a, "runs")) for a in ("A", "D", "E")}
    cross = A5.load_runs(os.path.join(root, "F_cross_r4"))
    uses = lambda r: r["converged"] and A5.isr_any(r["isr"]) > A5.USE      # noqa: E731
    fig, (b, c) = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})

    # (b) when: share of eventual users already using a thought at the end of each stage
    def curve(rs, K):
        rs = [r for r in rs if r["config"]["kstar"] == K and uses(r)]
        return [np.mean([any(e.get("stage_kmax") == s and "isr" in e and A5.isr_any(e["isr"]) > A5.USE
                             for e in r["curriculum_log"]) for r in rs]) for s in range(1, K + 1)], len(rs)
    lat_e = [r for r in arm["E"].values() if r["config"]["cond"] == "latent"]
    for rs, K, lab, col, mk in ((list(arm["A"].values()), 3, "solved, 3 hops", BLUE, "o"),
                                (list(arm["A"].values()), 4, "solved, 4 hops", BLUE, "s"),
                                (lat_e, 3, "unsolved, 3 hops", A.INK2, "o"),
                                (lat_e, 4, "unsolved, 4 hops", A.INK2, "s")):
        y, n = curve(rs, K)
        b.plot(range(1, K + 1), y, marker=mk, ms=3.5, lw=1.1, color=col, ls="-" if K == 3 else "--",
               label=f"{lab} (n={n})")
    b.set_xticks([1, 2, 3, 4])
    b.set_xlabel("end of curriculum stage (hops)")
    b.set_ylabel("share of eventual users\nalready using a thought")
    b.set_ylim(-0.04, 1.55)
    b.set_yticks([0, 0.5, 1])
    b.set_title("(a) when use appears", loc="left")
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
    c.set_ylabel("most-used thought")
    c.set_title("(b) what it holds", loc="left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig3_r5.pdf"))
    fig.savefig(os.path.join(OUT, "fig3_r5.png"), dpi=200)
    plt.close(fig)


def fig_history():
    """Workshop version of fig_start: seven histories of the same 36 seeds."""
    c = start_counts()
    COCO, LIGHT, GREY = "#d9963c", "#a9cbf2", "#c9ced6"
    rows = [(0, "all hops from the first step", c["nocur"], GREY, False),
            (1, "written steps turned into thoughts (Coconut)", c["coconut"], COCO, False),
            (2, "hops added one at a time", c["scratch"], "#6fa6e6", False),
            (4.1, "started from a model that answers directly", c["warm"], LIGHT, False),
            (5.1, "the same, after training both routes", c["mixed_direct"], LIGHT, True),
            (6.1, "forced through the thoughts, then released", c["forced"], BLUE, False),
            (7.1, "the same, after training both routes", c["mixed_thought"], BLUE, True)]
    fig, ax = plt.subplots(figsize=(5.5, 2.35))
    for y, _, v, col, hatch in rows:
        ax.barh(y, sum(v), 0.66, color=col, edgecolor="white" if hatch else "none", hatch="////" if hatch else None, linewidth=0)
        ax.text(sum(v) + 0.5, y, str(sum(v)), va="center", ha="left", fontsize=8, color=A.INK2, fontweight="bold")
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.5)
    for y, t in ((-0.85, "How is it taught?"), (3.25, "Which route comes first?")):
        ax.text(-0.02, y, t, ha="right", va="center", fontsize=7.5, fontweight="bold", color=A.INK2, transform=ax.get_yaxis_transform())
    ax.set_ylim(7.7, -1.3)
    ax.set_xlim(0, 39)
    ax.set_xticks([0, 9, 18, 27, 36])
    ax.set_xlabel("models, out of the same 36 seeds, whose answer depends on a thought")
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=A.GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_history.pdf"))
    fig.savefig(os.path.join(OUT, "fig_history.png"), dpi=200)
    plt.close(fig)


def fig_gpt2():
    """Round 11, one dot per run. (a) accuracy with thoughts, without them, and when another person is asked
    about; (b) the two groups of questions on which reading the name shows (not preregistered)."""
    root = os.path.join(os.path.dirname(HERE), "results_r11")
    with open(os.path.join(root, "posthoc_r11.json")) as f:
        post = json.load(f)["runs"]
    r13 = os.path.join(os.path.dirname(HERE), "results_r13")
    arms = [("PC", "Coconut's curriculum"), ("PZ", "same curriculum,\nthoughts left out"),
            ("PW", "Coconut, started from\nno-thought model"), ("PN", "thoughts,\nno curriculum"),
            ("PB", "no thoughts")]
    AMBER, GREY = "#d9963c", "#6b7480"
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 3.6), sharey=True)
    for i, (arm, _) in enumerate(arms):
        recs = []
        for fn in sorted(glob.glob(os.path.join(r13 if arm == "PZ" else root, arm, f"{arm}_s*.json"))):
            with open(fn) as f:
                recs.append(json.load(f))
        seeds = [str(r["seed"]) for r in recs]
        left = [([r["acc_choice"] for r in recs], BLUE, "o", True, -0.27)]
        if "erase_all" in recs[0]:
            left.append(([r["erase_all"]["choice_markers_only"] for r in recs], BLUE, "o", False, 0.0))
        left.append(([r["acc_choice_partners"] for r in recs], AMBER, "s", True, 0.27))
        P = (post[arm] if arm != "PZ" else
             {str(r["seed"]): {k: {"full": r["strata"][k]} for k in ("acc", "both_right")} for r in recs})
        right = [([P[x]["acc"]["full"]["twin, rule wrong, 3+ hops"] for x in seeds], AMBER, "s", True, -0.12),
                 ([P[x]["both_right"]["full"]["tie, 3+ hops"] for x in seeds], GREY, "D", True, 0.12)]
        for ax, series in ((a, left), (b, right)):
            for v, color, m, full, dy in series:
                ax.plot(v, [i + dy] * len(v), m, ms=4, mfc=color if full else "none", mec=color, mew=0.8, alpha=0.75, ls="none")
    for ax in (a, b):
        ax.axvline(0.5, color="#b8bec7", lw=0.8, ls=":", zorder=0)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(4.6, -0.55)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for y in (0.5, 1.5, 2.5, 3.5):
            ax.axhline(y, color="#eceff3", lw=0.7, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("share right")
    a.set_yticks(range(5))
    a.set_yticklabels([x for _, x in arms], fontsize=7)
    a.set_title("(a) all 800 held-out problems", loc="left")
    b.set_title("(b) where the shortcut does not help", loc="left")
    h = lambda c, m, full, lab: plt.Line2D([], [], marker=m, ls="none", ms=4, mfc=c if full else "none", mec=c, label=lab)  # noqa: E731
    a.legend(handles=[h(BLUE, "o", True, "with thoughts"), h(BLUE, "o", False, "thoughts removed"),
                      h(AMBER, "s", True, "another person asked about")], loc="upper center", bbox_to_anchor=(0.45, -0.2),
             frameon=False, ncol=1, handletextpad=0.2)
    b.legend(handles=[h(AMBER, "s", True, "another person, shortcut wrong"),
                      h(GREY, "D", True, "both versions right, shortcut tied")], loc="upper center", bbox_to_anchor=(0.5, -0.2),
             frameon=False, ncol=1, handletextpad=0.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_gpt2.pdf"))
    fig.savefig(os.path.join(OUT, "fig_gpt2.png"), dpi=200)
    plt.close(fig)


def fig_r14():
    """Round 14, one line or dot per run. (a) swap score during phase 2, in which nothing is hidden; (b) forced-choice
    accuracy with the thoughts and with all of them removed (descriptive)."""
    with open(os.path.join(os.path.dirname(HERE), "results_r14", "analysis_r14.json")) as f:
        arms = json.load(f)["arms"]
    AMBER = "#d9963c"
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.45), gridspec_kw={"width_ratios": [1.45, 1]})
    for arm, col, z in (("O", AMBER, 2), ("F", BLUE, 3)):
        for r in arms[arm]["runs"].values():
            e, y = zip(*[(x[0], x[1]) for x in r["isr_any_in_phase2"]])
            a.plot(e, y, color=col, lw=1.1, alpha=0.75, zorder=z, clip_on=False)
    for y in (0.3, 0.7):
        a.axhline(y, color="#b8bec7", lw=0.8, ls=":", zorder=0)
    a.text(0.2, 0.685, "above: uses a thought", fontsize=6.3, color=A.INK2, va="top")
    a.text(0.2, 0.285, "below: bypasses", fontsize=6.3, color=A.INK2, va="top")
    a.axvline(10, color="#b8bec7", lw=0.8, ls=":", zorder=0)
    a.text(10.25, 0.5, "learning rate\nstarts to fall", fontsize=6.3, color=A.INK2, va="center")
    a.text(20.5, 0.80, "forced\nfirst\n(12)", fontsize=7, color=A.INK, va="center")
    a.text(20.5, 0.02, "never\nforced\n(12)", fontsize=7, color=A.INK, va="center")
    a.set_xlim(0, 20)
    a.set_ylim(-0.02, 1.02)
    a.set_xticks(range(0, 21, 5))
    a.set_yticks([0, 0.5, 1])
    a.set_xlabel("epochs with nothing hidden")
    a.set_ylabel("swap score")
    a.set_title("(a) does use last?", loc="left")
    for i, (arm, col) in enumerate((("F", BLUE), ("O", AMBER))):
        rs = list(arms[arm]["runs"].values())
        b.plot([r["acc"] for r in rs], [i - 0.16] * len(rs), "o", ms=4.5, mfc=col, mec=col, mew=0.8, alpha=0.75, ls="none", clip_on=False)
        b.plot([r["removed"]["choice"] for r in rs], [i + 0.16] * len(rs), "o", ms=4.5, mfc="none", mec=col, mew=0.9, ls="none", clip_on=False)
    b.axvline(0.5, color="#b8bec7", lw=0.8, ls=":", zorder=0)
    b.set_xlim(0.45, 1.0)
    b.set_ylim(1.55, -0.55)
    b.set_yticks([0, 1])
    b.set_yticklabels(["forced\nfirst", "never\nforced"])
    b.tick_params(axis="y", length=0)
    b.set_xlabel("accuracy (0.5 is chance)")
    b.set_title("(b) without thoughts", loc="left")
    h = lambda full, lab: plt.Line2D([], [], marker="o", ls="none", ms=4.5, mfc=A.INK2 if full else "none", mec=A.INK2, label=lab)  # noqa: E731
    b.legend(handles=[h(True, "with thoughts"), h(False, "thoughts removed")], loc="center left", bbox_to_anchor=(0.1, 0.53),
             frameon=False, fontsize=6.5, handletextpad=0.2, labelspacing=0.3)
    for ax in (a, b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=3.2)
    fig.savefig(os.path.join(OUT, "fig_r14.pdf"))
    fig.savefig(os.path.join(OUT, "fig_r14.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_start()
    fig_setup()
    df, base = load()
    fig_cells(df, base)
    fig_switch(df)
    fig_r5()
    fig_gpt2()
    fig_r14()
    fig_history()
    print("wrote", sorted(os.listdir(OUT)))
