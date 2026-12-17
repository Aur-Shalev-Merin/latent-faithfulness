"""Round 8 analysis (PREREG_R8.md). Every decision rule is a pure function, tested on synthetic data in
tests/test_analyze_r8.py before any R8 run exists.

Usage: python src/analyze_r8.py [--root results_r8] [--r4 results_r4] [--r5 results_r5] [--r7 results_r7]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from analyze_r5 import USE, isr_any, wilson, j_star, load_runs, r4_runs  # noqa: E402
from analyze_r7 import CONVERGE, st, eot_attn_to_x, converged, mcnemar, trajectory  # noqa: E402
import grid_r7 as G7  # noqa: E402
import grid_r8 as G  # noqa: E402

SOLVED, UNSOLVED = 0.999, 0.99      # cell classes from the mean no-thought accuracy b (R4 definitions)
MIN_H8A, H8A_SUPPORT, H8A_FALSIFY = 20, 0.90, 0.70
MIN_S8, S8_LEARNED, S8_NOT = 30, 0.80, 0.50
MIN_H8B, H8B_ENOUGH, H8B_STAGES = 30, 0.30, 0.10


# ---------------------------------------------------------------- decision rules
def cell_class(accs, n_expected):
    """Need without the curriculum: class of a cell from its no-thought (KB) runs. A cell is classified
    only when all of its runs exist."""
    if len(accs) < n_expected:
        return "incomplete"
    b = float(np.mean(accs))
    if b >= SOLVED:
        return "solved"
    if b >= UNSOLVED:
        return "nearly_solved"
    return "unsolved"


def decide_H8a(n_use, n):
    """H8a: without the curriculum, thought models use their thoughts where thoughts are needed.
    n_use: users among n converged K runs in cells that KB leaves unsolved."""
    if n < MIN_H8A:
        return "not evaluable"
    share = n_use / n
    if share >= H8A_SUPPORT:
        return "supported"
    if share < H8A_FALSIFY:
        return "falsified"
    return "partial"


def decide_S8(n_conv, n):
    """S8: without the curriculum, thought models learn the cells that need thoughts (accuracy >= 0.95)."""
    if n < MIN_S8:
        return "not evaluable"
    share = n_conv / n
    if share >= S8_LEARNED:
        return "learned"
    if share < S8_NOT:
        return "not learned"
    return "partly learned"


def decide_H8b(n_m, n, p_vs_i):
    """H8b: which part of the curriculum creates use where thoughts are not needed.
    n_m: users among n evaluable seeds trained on the hop mixture without stages (M); p_vs_i: exact
    one-sided McNemar, M more users than R7 arm I (all batches at k*)."""
    if n < MIN_H8B:
        return "not evaluable"
    share = n_m / n
    if share >= H8B_ENOUGH and p_vs_i < 0.05:
        return "mixture enough"
    if share < H8B_STAGES:
        return "stages needed"
    return "partial"


def first_use_step(log):
    """First logged main-phase step with a swap score above 0.7 (converged or not), else None."""
    for e in log:
        if isr_any(e["isr"]) > USE:
            return e["step"]
    return None


def first_converged_status(log):
    t = [s for s in trajectory(log) if s != "not_converged"]
    return t[0] if t else "never_converged"


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir, r5dir, r7dir):
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("K", "KB", "M")}
    R4 = r4_runs(r4dir)
    E = load_runs(os.path.join(r5dir, "E", "runs")) if r5dir else {}
    I7 = load_runs(os.path.join(r7dir, "I", "runs")) if r7dir else {}
    nK, nM = len(G.K_CELLS) * len(G.K_SEEDS), len(G.M_CELLS) * len(G.M_SEEDS)
    res = {"checks": {"runs": {"K": {"expected": nK, "found": len(arms["K"])},
                               "KB": {"expected": nK, "found": len(arms["KB"])},
                               "M": {"expected": nM, "found": len(arms["M"])}}}}
    lat = list(arms["K"].values()) + list(arms["M"].values())
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in lat)}/{len(lat)}"
    res["checks"]["single_stage_fixed_K_KB"] = all(r["config"]["no_curriculum"] == "fixed" and len(r["curriculum_log"]) == 1
                                                   for a in ("K", "KB") for r in arms[a].values())
    res["checks"]["single_stage_mix_M"] = all(r["config"]["no_curriculum"] == "mix" and len(r["curriculum_log"]) == 1
                                              for r in arms["M"].values())
    res["checks"]["block_and_mix_off"] = all(not r["config"]["block_start"] and not r["config"]["mix_routes"] for r in lat)

    # ---- need without the curriculum (KB) and the K rows
    cells = {}
    for L, k in G.K_CELLS:
        accs = [arms["KB"][G.k_name(L, k, s, "baseline")]["acc_at_kstar"] for s in G.K_SEEDS
                if G.k_name(L, k, s, "baseline") in arms["KB"]]
        e_accs = [E[f"L{L}_k{k}_baseline_s{s}"]["acc_at_kstar"] for s in G.K_SEEDS if f"L{L}_k{k}_baseline_s{s}" in E]
        cells[f"L{L}k{k}"] = {"b_no_curriculum": float(np.mean(accs)) if accs else None, "n": len(accs),
                              "class": cell_class(accs, len(G.K_SEEDS)),
                              "b_R5_E_with_curriculum": float(np.mean(e_accs)) if e_accs else None}
    krows = []
    for L, k in G.K_CELLS:
        for s in G.K_SEEDS:
            r = arms["K"].get(G.k_name(L, k, s))
            krows.append({"cell": f"L{L}k{k}", "seed": s, "K": st(r), "K_acc": r["acc_at_kstar"] if r else None,
                          "KB_acc": (arms["KB"].get(G.k_name(L, k, s, "baseline")) or {}).get("acc_at_kstar"),
                          "E": st(E.get(f"L{L}_k{k}_latent_s{s}")) if f"L{L}_k{k}_latent_s{s}" in E else "not_in_E"})
    res["need_without_curriculum"] = cells
    res["runs_K"] = krows

    # ---- H8a: use where thoughts are needed, without the curriculum
    ev = [x for x in krows if cells[x["cell"]]["class"] == "unsolved" and converged(x["K"])]
    nu = sum(x["K"] == "use" for x in ev)
    res["H8a"] = {"cells_unsolved": [c for c, v in cells.items() if v["class"] == "unsolved"],
                  "n_evaluable": len(ev), "use": nu, "share": nu / len(ev) if ev else None,
                  "wilson": wilson(nu, len(ev)), "status_counts": dict(Counter(x["K"] for x in ev)),
                  "excluded_not_converged_in_unsolved": sum(cells[x["cell"]]["class"] == "unsolved"
                                                            and not converged(x["K"]) for x in krows),
                  "verdict": decide_H8a(nu, len(ev))}

    # ---- S8: do thought models learn these cells without the curriculum
    found = [x for x in krows if x["K"] != "missing"]
    nc = sum(converged(x["K"]) for x in found)
    res["S8"] = {"n": len(found), "converged": nc, "share": nc / len(found) if found else None,
                 "wilson": wilson(nc, len(found)),
                 "converged_by_cell": {c: f"{sum(converged(x['K']) for x in found if x['cell'] == c)}/"
                                          f"{sum(x['cell'] == c for x in found)}" for c in cells},
                 "verdict": decide_S8(nc, len(found))}

    # ---- H8b: the hop mixture without stages, in cells that do not need thoughts
    mrows = []
    for L, k in G.M_CELLS:
        for s in G.M_SEEDS:
            mrows.append({"cell": f"L{L}k{k}", "seed": s, "M": st(arms["M"].get(G.m_name(L, k, s))),
                          "R4": st(R4.get((L, k, "latent", s))), "I": st(I7.get(G7.i_name(L, k, s)))})
    res["runs_M"] = mrows
    ev = [x for x in mrows if converged(x["M"]) and converged(x["R4"]) and converged(x["I"])]
    n_m, n_i, mi, im, p_i = mcnemar(ev, "M", "I")
    _, n_r4, mr, rm, p_r4 = mcnemar(ev, "M", "R4")
    res["H8b"] = {"n_evaluable": len(ev), "M_use": n_m, "I_use": n_i, "R4_use": n_r4,
                  "share_M": n_m / len(ev) if ev else None, "wilson_M": wilson(n_m, len(ev)),
                  "discordant_M_only_vs_I": mi, "discordant_I_only": im, "mcnemar_p_M_more_than_I": p_i,
                  "discordant_M_only_vs_R4": mr, "discordant_R4_only": rm,
                  "mcnemar_p_M_more_than_R4_descriptive": p_r4,
                  "excluded": {"M_not_converged_or_missing": sum(not converged(x["M"]) for x in mrows),
                               "R4_not_converged_or_missing": sum(not converged(x["R4"]) for x in mrows),
                               "I_not_converged_or_missing": sum(not converged(x["I"]) for x in mrows)},
                  "verdict": decide_H8b(n_m, len(ev), p_i)}

    # ---- descriptive
    desc = {}
    desc["K_use_by_cell"] = {c: dict(Counter(x["K"] for x in krows if x["cell"] == c)) for c in cells}
    desc["K_use_in_cells_not_unsolved"] = {c: dict(Counter(x["K"] for x in krows if x["cell"] == c))
                                           for c, v in cells.items() if v["class"] != "unsolved"}
    both = [x for x in krows if x["E"] != "not_in_E"]
    desc["K_vs_R5_E_same_seeds"] = {"n": len(both), "pairs (K|E)": dict(sorted(Counter(f"{x['K']}|{x['E']}" for x in both).items()))}
    desc["M_use_by_cell"] = {c: {a: sum(x[a] == "use" for x in mrows if x["cell"] == c) for a in ("M", "R4", "I")}
                             for c in sorted({x["cell"] for x in mrows})}
    desc["M_vs_R4_same_seeds"] = dict(sorted(Counter(f"{x['M']}|{x['R4']}" for x in mrows).items()))
    for a in ("K", "KB", "M"):
        v = list(arms[a].values())
        if v:
            stp = [r["curriculum_log"][-1]["steps"] for r in v]
            desc[f"{a}_steps_to_criterion"] = {"median": float(np.median(stp)), "min": min(stp), "max": max(stp),
                                               "reached_criterion": f"{sum(r['curriculum_log'][-1]['mastered'] for r in v)}/{len(v)}",
                                               "converged": f"{sum(r['converged'] for r in v)}/{len(v)}"}
    ev_e = [r for r in E.values() if r["config"]["cond"] == "latent" and r["config"]["seed"] in G.K_SEEDS]
    if ev_e:
        desc["R5_E_thought_curriculum_steps_median"] = float(np.median([r["curriculum_log"][-1]["steps"] for r in ev_e]))
    for a in ("K", "M"):
        tr, fu = Counter(), []
        for r in arms[a].values():
            log = r.get("main_isr_log", [])
            tr[f"{first_converged_status(log)}->{st(r)}"] += 1
            if st(r) == "use":
                fu.append(first_use_step(log))
        desc[f"{a}_first_converged_status_to_final"] = dict(sorted(tr.items()))
        desc[f"{a}_users_first_logged_use_step"] = dict(sorted(Counter(str(x) for x in fu).items()))
        reads = Counter()
        for r in arms[a].values():
            if r["converged"] and isr_any(r["isr"]) > USE:
                j = j_star(r["isr"])
                reads[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
        desc[f"{a}_cross_readout_users_jstar_by_mhat"] = dict(sorted(reads.items()))
        att = {}
        for lab in ("use", "bypass", "middle"):
            v = [eot_attn_to_x(r) for r in arms[a].values() if st(r) == lab]
            if v:
                att[lab] = {"n": len(v), "median": float(np.median(v))}
        desc[f"{a}_eot_attention_to_x_maxhead"] = att
    res["descriptive"] = desc
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r8"))
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--r5", default=os.path.join(ROOT, "results_r5"))
    p.add_argument("--r7", default=os.path.join(ROOT, "results_r7"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = analyze(a.root, a.r4, a.r5, a.r7)
    out = a.out or os.path.join(a.root, "analysis_r8.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for key in ("checks", "need_without_curriculum", "H8a", "S8", "H8b"):
        print(key, json.dumps(res[key], indent=1))


if __name__ == "__main__":
    main()
