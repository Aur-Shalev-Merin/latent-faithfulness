"""Round 9 analysis (PREREG_R9.md). Every decision rule is a pure function, tested on synthetic data in
tests/test_analyze_r9.py before any R9 run exists.

Usage: python src/analyze_r9.py [--root results_r9] [--r4 results_r4] [--r7 results_r7] [--r8 results_r8]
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

from analyze_r5 import USE, BYPASS, isr_any, wilson, j_star, load_runs, r4_runs  # noqa: E402
from analyze_r7 import CONVERGE, st, eot_attn_to_x, converged  # noqa: E402
from analyze_r8 import first_use_step, first_converged_status  # noqa: E402
import grid_r9 as G  # noqa: E402

SOLVED, UNSOLVED = 0.999, 0.99      # cell classes from the mean no-thought accuracy b (R4 definitions)
NEED_BYPASS, NEED_USE = 0.90, 0.20  # R4's rule for the necessity hypothesis (A1 and KA)
MIN_H9A = 15                        # converged thought runs in L2 k*=2
MIN_H9B_RUNS, MIN_H9B_CELLS = 30, 2
MIN_S9, S9_LEARNED, S9_NOT = 40, 0.80, 0.50
PRIMARY_CELL = (2, 2)
TOL = 1e-9                          # floating-point slack at the class boundaries; one answer in 4,000 is 2.5e-4


# ---------------------------------------------------------------- decision rules
def cell_class(accs, n_expected):
    """Need without the curriculum: class of a cell from its no-thought (NB) runs. A cell is classified
    only when all of its runs exist."""
    if len(accs) < n_expected:
        return "incomplete"
    b = float(np.mean(accs))
    if b >= SOLVED - TOL:
        return "solved"
    if b >= UNSOLVED - TOL:
        return "nearly_solved"
    return "unsolved"


def decide_need(n_bypass, n_use, n, n_min):
    """R4's rule: in settings that no-thought models solve, thought models bypass their thoughts.
    Supported if at least 90% of n converged runs bypass; falsified if more than 20% use a thought."""
    if n < n_min:
        return "not evaluable"
    if n_bypass / n >= NEED_BYPASS:
        return "supported"
    if n_use / n > NEED_USE:
        return "falsified"
    return "partial"


def decide_H9a(cls, n_bypass, n_use, n):
    """H9a (primary): without the curriculum, thought models bypass their thoughts in L2 k*=2. Evaluable only
    if the no-thought models trained the same way solve L2 k*=2, with at least 15 converged thought runs."""
    if cls != "solved":
        return "not evaluable"
    return decide_need(n_bypass, n_use, n, MIN_H9A)


def decide_H9b(n_bypass, n_use, n, n_cells):
    """H9b: the same rule over every R9 cell that the no-thought models solve (at least 30 converged runs
    from at least 2 cells)."""
    if n_cells < MIN_H9B_CELLS:
        return "not evaluable"
    return decide_need(n_bypass, n_use, n, MIN_H9B_RUNS)


def decide_S9(n_conv, n):
    """S9: without the curriculum, thought models learn these cells (accuracy >= 0.95)."""
    if n < MIN_S9:
        return "not evaluable"
    share = n_conv / n
    if share >= S9_LEARNED:
        return "learned"
    if share < S9_NOT:
        return "not learned"
    return "partly learned"


def swap_bin(x):
    return "<0.1" if x < 0.1 else "0.1-0.3" if x < BYPASS else "0.3-0.7" if x <= USE else "0.7-0.9" if x <= 0.9 else ">0.9"


def influence_over_training(log):
    """Largest logged swap score before the run first logs accuracy >= 0.95, and from then on (None if empty)."""
    pre = [isr_any(e["isr"]) for e in log if e["acc"] < CONVERGE]
    i = next((n for n, e in enumerate(log) if e["acc"] >= CONVERGE), None)
    post = [isr_any(e["isr"]) for e in log[i:]] if i is not None else []
    return (max(pre) if pre else None), (max(post) if post else None)


def _rng(v):
    v = [float(x) for x in v if x is not None]
    return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else None


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir, r7dir=None, r8dir=None):
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("N", "NB")}
    R4 = r4_runs(r4dir)
    n_exp = len(G.CELLS) * len(G.SEEDS)
    res = {"checks": {"runs": {a: {"expected": n_exp, "found": len(arms[a])} for a in ("N", "NB")}}}
    lat = list(arms["N"].values())
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in lat)}/{len(lat)}"
    res["checks"]["single_stage_fixed"] = all(r["config"]["no_curriculum"] == "fixed" and len(r["curriculum_log"]) == 1
                                              for a in ("N", "NB") for r in arms[a].values())
    res["checks"]["block_and_mix_off"] = all(not r["config"]["block_start"] and not r["config"]["mix_routes"] for r in lat)

    # ---- need without the curriculum (NB), next to R4's fully trained no-thought models (with the curriculum)
    cells = {}
    for L, k in G.CELLS:
        accs = [arms["NB"][G.n_name(L, k, s, "baseline")]["acc_at_kstar"] for s in G.SEEDS
                if G.n_name(L, k, s, "baseline") in arms["NB"]]
        r4b = [R4[(L, k, "baseline", s)]["acc_at_kstar"] for s in G.SEEDS if (L, k, "baseline", s) in R4]
        diff = [arms["NB"][G.n_name(L, k, s, "baseline")]["acc_at_kstar"] - R4[(L, k, "baseline", s)]["acc_at_kstar"]
                for s in G.SEEDS if G.n_name(L, k, s, "baseline") in arms["NB"] and (L, k, "baseline", s) in R4]
        cells[f"L{L}k{k}"] = {"b_no_curriculum": float(np.mean(accs)) if accs else None, "n": len(accs),
                              "class": cell_class(accs, len(G.SEEDS)),
                              "b_R4_with_curriculum": float(np.mean(r4b)) if r4b else None,
                              "class_R4_with_curriculum": cell_class(r4b, len(G.SEEDS)),
                              "no_curriculum_minus_R4_same_seed": _rng(diff),
                              "seeds_better_without_curriculum": sum(d > 0 for d in diff),
                              "seeds_worse_without_curriculum": sum(d < 0 for d in diff)}
    rows = []
    for L, k in G.CELLS:
        for s in G.SEEDS:
            r = arms["N"].get(G.n_name(L, k, s))
            rows.append({"cell": f"L{L}k{k}", "seed": s, "N": st(r), "N_swap": isr_any(r["isr"]) if r else None,
                         "N_acc": r["acc_at_kstar"] if r else None,
                         "NB_acc": (arms["NB"].get(G.n_name(L, k, s, "baseline")) or {}).get("acc_at_kstar"),
                         "R4": st(R4.get((L, k, "latent", s)))})
    res["need_without_curriculum"] = cells
    res["runs"] = rows

    # ---- H9a: L2 k*=2, shallow and (if NB solves it) not in need of thoughts
    pc = "L{}k{}".format(*PRIMARY_CELL)
    ev = [x for x in rows if x["cell"] == pc and converged(x["N"])]
    nu, nb = sum(x["N"] == "use" for x in ev), sum(x["N"] == "bypass" for x in ev)
    res["H9a"] = {"cell": pc, "class": cells[pc]["class"], "n_evaluable": len(ev), "use": nu, "bypass": nb,
                  "middle": sum(x["N"] == "middle" for x in ev),
                  "share_bypass": nb / len(ev) if ev else None, "wilson_bypass": wilson(nb, len(ev)),
                  "share_use": nu / len(ev) if ev else None, "wilson_use": wilson(nu, len(ev)),
                  "excluded_not_converged": sum(x["cell"] == pc and not converged(x["N"]) for x in rows),
                  "R4_same_seeds_use": sum(x["cell"] == pc and x["R4"] == "use" for x in rows),
                  "verdict": decide_H9a(cells[pc]["class"], nb, nu, len(ev))}

    # ---- H9b: every R9 cell that NB solves
    solved = [c for c, v in cells.items() if v["class"] == "solved"]
    ev = [x for x in rows if x["cell"] in solved and converged(x["N"])]
    nu, nb = sum(x["N"] == "use" for x in ev), sum(x["N"] == "bypass" for x in ev)
    n_cells = len({x["cell"] for x in ev})
    res["H9b"] = {"cells_solved": solved, "n_cells_with_runs": n_cells, "n_evaluable": len(ev), "use": nu,
                  "bypass": nb, "share_bypass": nb / len(ev) if ev else None, "wilson_bypass": wilson(nb, len(ev)),
                  "share_use": nu / len(ev) if ev else None, "wilson_use": wilson(nu, len(ev)),
                  "verdict": decide_H9b(nb, nu, len(ev), n_cells)}

    # ---- S9: do thought models learn these cells without the curriculum
    found = [x for x in rows if x["N"] != "missing"]
    nc = sum(converged(x["N"]) for x in found)
    res["S9"] = {"n": len(found), "converged": nc, "share": nc / len(found) if found else None,
                 "wilson": wilson(nc, len(found)),
                 "converged_by_cell": {c: f"{sum(converged(x['N']) for x in found if x['cell'] == c)}/"
                                          f"{sum(x['cell'] == c for x in found)}" for c in cells},
                 "verdict": decide_S9(nc, len(found))}

    # ---- descriptive
    desc = {}
    desc["N_status_by_cell"] = {c: dict(Counter(x["N"] for x in rows if x["cell"] == c)) for c in cells}
    desc["R4_status_by_cell_same_seeds"] = {c: dict(Counter(x["R4"] for x in rows if x["cell"] == c)) for c in cells}
    desc["N_vs_R4_same_seeds (N|R4)"] = {c: dict(sorted(Counter(f"{x['N']}|{x['R4']}" for x in rows if x["cell"] == c).items()))
                                         for c in cells}
    desc["N_in_cells_not_solved"] = {c: dict(Counter(x["N"] for x in rows if x["cell"] == c))
                                     for c, v in cells.items() if v["class"] != "solved"}
    desc["N_swap_score_bins_converged"] = dict(Counter(swap_bin(x["N_swap"]) for x in rows if converged(x["N"])))
    for a in ("N", "NB"):
        v = list(arms[a].values())
        if v:
            desc[f"{a}_steps_to_criterion_by_cell"] = {
                f"L{L}k{k}": _rng([r["curriculum_log"][-1]["steps"] for r in v
                                   if (r["config"]["L"], r["config"]["kstar"]) == (L, k)]) for L, k in G.CELLS}
            desc[f"{a}_reached_criterion"] = f"{sum(r['curriculum_log'][-1]['mastered'] for r in v)}/{len(v)}"
    desc["R4_curriculum_steps_by_cell_same_seeds"] = {
        f"L{L}k{k}": {c: _rng([R4[(L, k, c, s)]["curriculum_log"][-1]["steps"] for s in G.SEEDS if (L, k, c, s) in R4])
                      for c in ("latent", "baseline")} for L, k in G.CELLS}
    tr, fu, pre, post = Counter(), [], [], []
    for r in lat:
        log = r.get("main_isr_log", [])
        tr[f"{first_converged_status(log)}->{st(r)}"] += 1
        if st(r) == "use":
            fu.append(first_use_step(log))
        a, b = influence_over_training(log)
        (pre.append(a) if a is not None else None)
        (post.append(b) if b is not None and st(r) != "use" else None)
    desc["N_first_converged_status_to_final"] = dict(sorted(tr.items()))
    desc["N_users_first_logged_use_step"] = dict(sorted(Counter(str(x) for x in fu).items()))
    desc["N_largest_swap_before_first_converged_log_point"] = _rng(pre)
    desc["N_non_users_largest_swap_from_first_converged_log_point"] = _rng(post)
    reads = Counter()
    for r in lat:
        if st(r) == "use":
            j = j_star(r["isr"])
            reads[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
    desc["N_cross_readout_users_jstar_by_mhat"] = dict(sorted(reads.items()))
    att = {}
    for lab in ("use", "bypass", "middle"):
        v = [eot_attn_to_x(r) for r in lat if st(r) == lab]
        if v:
            att[lab] = {"n": len(v), "median": float(np.median(v))}
    desc["N_eot_attention_to_x_maxhead"] = att

    # every setting trained without the curriculum so far (R7 arm I, R8 arm K, R9 arm N), by class
    allc = {}
    srcs = [(r7dir, "I", "IB", "_latent_", "_baseline_"), (r8dir, "K", "KB", "_latent_", "_baseline_"),
            (root, "N", "NB", "_latent_", "_baseline_")]
    for d, la, ba, _, _ in srcs:
        if not d or not os.path.isdir(os.path.join(d, la, "runs")):
            continue
        L_runs, B_runs = load_runs(os.path.join(d, la, "runs")), load_runs(os.path.join(d, ba, "runs"))
        for L, k in sorted({(r["config"]["L"], r["config"]["kstar"]) for r in L_runs.values()}):
            bl = [r["acc_at_kstar"] for r in B_runs.values() if (r["config"]["L"], r["config"]["kstar"]) == (L, k)]
            sts = Counter(st(r) for r in L_runs.values() if (r["config"]["L"], r["config"]["kstar"]) == (L, k))
            allc[f"L{L}k{k}"] = {"source": la, "b": float(np.mean(bl)) if bl else None,
                                 "class": cell_class(bl, len(bl)) if bl else None, "status": dict(sts)}
    desc["all_settings_without_curriculum"] = allc
    res["descriptive"] = desc
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r9"))
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--r7", default=os.path.join(ROOT, "results_r7"))
    p.add_argument("--r8", default=os.path.join(ROOT, "results_r8"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = analyze(a.root, a.r4, a.r7, a.r8)
    out = a.out or os.path.join(a.root, "analysis_r9.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for key in ("checks", "need_without_curriculum", "H9a", "H9b", "S9"):
        print(key, json.dumps(res[key], indent=1))


if __name__ == "__main__":
    main()
