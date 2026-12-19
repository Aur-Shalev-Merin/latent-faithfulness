"""Round 10 analysis (PREREG_R10.md). Every decision rule is a pure function, tested on synthetic data in
tests/test_analyze_r10.py before any R10 run exists.

Usage: python src/analyze_r10.py [--root results_r10] [--r4 results_r4] [--r5 results_r5] [--r7 results_r7]
                                 [--r8 results_r8] [--r9 results_r9]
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

from analyze_r5 import USE, isr_any, wilson, j_star, load_runs, r4_runs, status  # noqa: E402
from analyze_r7 import CONVERGE, st, eot_attn_to_x, converged, mcnemar  # noqa: E402
from analyze_r8 import first_use_step, first_converged_status  # noqa: E402
from run_cell import run_name  # noqa: E402
import grid_r7 as G7  # noqa: E402
import grid_r8 as G8  # noqa: E402
import grid_r9 as G9  # noqa: E402
import grid_r10 as G  # noqa: E402

ENOUGH, NONE = 0.30, 0.10            # H8b's thresholds
MIN_H10A, MIN_H10B, MIN_H10C = 30, 30, 60
MIN_S10, S10_LEARNED, S10_NOT = 100, 0.80, 0.50
ALPHA = 0.05


# ---------------------------------------------------------------- decision rules
def decide_creates_use(n_use, n, p_vs_ref, n_min):
    """H10a / H10c: Coconut's curriculum creates use where thoughts are not needed.
    n_use: users among n evaluable seeds trained with Coconut's curriculum; p_vs_ref: exact one-sided
    McNemar, more users than the same seeds trained at k* from the start without any curriculum."""
    if n < n_min:
        return "not evaluable"
    share = n_use / n
    if share >= ENOUGH and p_vs_ref < ALPHA:
        return "creates use"
    if share < NONE:
        return "does not create use"
    return "partial"


def decide_H10a(n_use, n, p_vs_i):
    return decide_creates_use(n_use, n, p_vs_i, MIN_H10A)


def decide_H10c(n_use, n, p_vs_n):
    return decide_creates_use(n_use, n, p_vs_n, MIN_H10C)


def decide_H10b(n_c, n_cd, n, p_c_more_than_cd):
    """H10b: under Coconut's curriculum, a start from a no-thought model that solves the task blocks use.
    Evaluable only with at least 30 seeds evaluable in both arms and at least 30% users in C among them
    (without use in C there is nothing to block)."""
    if n < MIN_H10B or n_c / n < ENOUGH:
        return "not evaluable"
    share = n_cd / n
    if share <= NONE and p_c_more_than_cd < ALPHA:
        return "route persists"
    if share >= ENOUGH and p_c_more_than_cd >= ALPHA:
        return "route does not persist"
    return "partial"


def decide_S10(n_conv, n):
    """S10: thought models trained with Coconut's curriculum learn the task (accuracy >= 0.95 at k*)."""
    if n < MIN_S10:
        return "not evaluable"
    share = n_conv / n
    if share >= S10_LEARNED:
        return "learned"
    if share < S10_NOT:
        return "not learned"
    return "partly learned"


def stage_status(entry):
    """Status at the end of a Coconut stage: stage-format accuracy >= 0.95 counts as converged; the swap
    score is the largest over that stage's thoughts. Stage 0 has no thoughts."""
    if "isr" not in entry:
        return "no_thoughts"
    return status(max(v["isr"] for v in entry["isr"].values()), entry["acc_stage_format"] >= CONVERGE)


def first_use_stage(curriculum_log):
    for e in curriculum_log:
        if stage_status(e) == "use":
            return e["coconut_stage"]
    return None


def snap_st(r):
    s = r.get("snapshot") if r else None
    if not s:
        return "missing"
    return status(s["isr_max"], s["converged"])


def _test(rows, a, b):
    na, nb, ab, ba, p = mcnemar(rows, a, b)
    _, _, _, _, p_rev = mcnemar(rows, b, a)
    return {"n": len(rows), f"{a}_use": na, f"{b}_use": nb, f"{a}_only": ab, f"{b}_only": ba,
            f"p_{a}_more": p, f"p_{b}_more": p_rev}


def paired(rows, a, b):
    return _test([x for x in rows if converged(x[a]) and converged(x[b])], a, b)


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir, r5dir, r7dir, r8dir, r9dir):
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("C", "CD", "C9", "ID")}
    R4 = r4_runs(r4dir)
    D5 = load_runs(os.path.join(r5dir, "D", "runs")) if r5dir else {}
    I7 = load_runs(os.path.join(r7dir, "I", "runs")) if r7dir else {}
    JD2 = load_runs(os.path.join(r7dir, "JD2", "runs")) if r7dir else {}
    M8 = load_runs(os.path.join(r8dir, "M", "runs")) if r8dir else {}
    N9 = load_runs(os.path.join(r9dir, "N", "runs")) if r9dir else {}
    n36, n80 = len(G.CELLS) * len(G.SEEDS), len(G.C9_CELLS) * len(G.C9_SEEDS)
    res = {"checks": {"runs": {"C": {"expected": n36, "found": len(arms["C"])},
                               "CD": {"expected": n36, "found": len(arms["CD"])},
                               "C9": {"expected": n80, "found": len(arms["C9"])},
                               "ID": {"expected": n36, "found": len(arms["ID"])}}}}
    allr = [r for a in arms.values() for r in a.values()]
    coco = [r for a in ("C", "CD", "C9") for r in arms[a].values()]
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in allr)}/{len(allr)}"
    res["checks"]["coconut_flags"] = all(r["config"]["coconut"] and r["config"]["cond"] == "latent"
                                         and not r["config"]["block_start"] and not r["config"]["mix_routes"]
                                         and r["config"]["no_curriculum"] in ("", None) for r in coco)
    res["checks"]["ID_single_stage_fixed"] = all(not r["config"]["coconut"] and r["config"]["no_curriculum"] == "fixed"
                                                 and len(r["curriculum_log"]) == 1 for r in arms["ID"].values())
    res["checks"]["stages_in_order"] = all([e["coconut_stage"] for e in r["curriculum_log"]]
                                           == list(range(len(r["curriculum_log"]))) for r in coco)
    res["checks"]["reached_final_stage"] = f"{sum(r['reached_final_stage'] for r in coco)}/{len(coco)}"
    res["checks"]["warm_start_only_CD_ID"] = (all(r["config"]["warm_start"] for a in ("CD", "ID") for r in arms[a].values())
                                              and not any(r["config"]["warm_start"] for a in ("C", "C9")
                                                          for r in arms[a].values()))

    rows = []
    for L, k in G.CELLS:
        for s in G.SEEDS:
            rows.append({"cell": f"L{L}k{k}", "seed": s,
                         "C": st(arms["C"].get(G.c_name(L, k, s, "C"))),
                         "CD": st(arms["CD"].get(G.c_name(L, k, s, "CD"))),
                         "ID": st(arms["ID"].get(G.c_name(L, k, s, "ID"))),
                         "I": st(I7.get(G7.i_name(L, k, s))), "R4": st(R4.get((L, k, "latent", s))),
                         "M": st(M8.get(G8.m_name(L, k, s))),
                         "D": st(D5.get(run_name(L, k, "latent", s, tag="warm"))),
                         "JD2": st(JD2.get(G7.j2_name(L, k, s, "D")))})
    rows9 = []
    for L, k in G.C9_CELLS:
        for s in G.C9_SEEDS:
            rows9.append({"cell": f"L{L}k{k}", "seed": s, "C9": st(arms["C9"].get(G.c_name(L, k, s, "C9"))),
                          "N": st(N9.get(G9.n_name(L, k, s))), "R4": st(R4.get((L, k, "latent", s)))})
    res["runs_36"], res["runs_80"] = rows, rows9

    # ---- H10a: Coconut's curriculum against no curriculum (R7 arm I), same seeds
    ev = [x for x in rows if converged(x["C"]) and converged(x["I"])]
    n_c, n_i, ci, ic, p = mcnemar(ev, "C", "I")
    res["H10a"] = {"n_evaluable": len(ev), "C_use": n_c, "I_use": n_i, "share_C": n_c / len(ev) if ev else None,
                   "wilson_C": wilson(n_c, len(ev)), "discordant_C_only": ci, "discordant_I_only": ic,
                   "mcnemar_p_C_more_than_I": p, "status_counts_C": dict(Counter(x["C"] for x in ev)),
                   "excluded": {"C_not_converged_or_missing": sum(not converged(x["C"]) for x in rows),
                                "I_not_converged_or_missing": sum(not converged(x["I"]) for x in rows)},
                   "verdict": decide_H10a(n_c, len(ev), p)}

    # ---- H10b: a start from the solving no-thought model, under Coconut's curriculum
    ev = [x for x in rows if converged(x["C"]) and converged(x["CD"])]
    n_c, n_cd, ccd, cdc, p = mcnemar(ev, "C", "CD")
    res["H10b"] = {"n_evaluable": len(ev), "C_use": n_c, "CD_use": n_cd,
                   "share_C": n_c / len(ev) if ev else None, "share_CD": n_cd / len(ev) if ev else None,
                   "wilson_CD": wilson(n_cd, len(ev)), "discordant_C_only": ccd, "discordant_CD_only": cdc,
                   "mcnemar_p_C_more_than_CD": p, "status_counts_CD": dict(Counter(x["CD"] for x in ev)),
                   "excluded_CD_not_converged_or_missing": sum(not converged(x["CD"]) for x in rows),
                   "verdict": decide_H10b(n_c, n_cd, len(ev), p) if ev else "not evaluable"}

    # ---- H10c: the same in R9's cells, against R9 arm N (no curriculum), same seeds
    ev = [x for x in rows9 if converged(x["C9"]) and converged(x["N"])]
    n_c9, n_n, cn, nc, p = mcnemar(ev, "C9", "N")
    res["H10c"] = {"n_evaluable": len(ev), "C9_use": n_c9, "N_use": n_n,
                   "share_C9": n_c9 / len(ev) if ev else None, "wilson_C9": wilson(n_c9, len(ev)),
                   "discordant_C9_only": cn, "discordant_N_only": nc, "mcnemar_p_C9_more_than_N": p,
                   "by_cell": {c: {a: sum(x[a] == "use" for x in ev if x["cell"] == c) for a in ("C9", "N")}
                               | {"n": sum(x["cell"] == c for x in ev)} for c in sorted({x["cell"] for x in rows9})},
                   "excluded": {"C9_not_converged_or_missing": sum(not converged(x["C9"]) for x in rows9),
                                "N_not_converged_or_missing": sum(not converged(x["N"]) for x in rows9)},
                   "verdict": decide_H10c(n_c9, len(ev), p)}

    # ---- S10 (the three Coconut arms)
    found = coco
    nconv = sum(r["converged"] for r in found)
    res["S10"] = {"n": len(found), "converged": nconv, "share": nconv / len(found) if found else None,
                  "wilson": wilson(nconv, len(found)),
                  "by_arm": {a: f"{sum(r['converged'] for r in arms[a].values())}/{len(arms[a])}" for a in arms},
                  "note": "the verdict counts C, CD and C9; by_arm also shows ID",
                  "verdict": decide_S10(nconv, len(found))}

    # ---- descriptive (named in PREREG_R10.md; no verdicts)
    desc = {}
    desc["C_vs_R4_hop_curriculum"] = paired(rows, "C", "R4")
    desc["C_vs_R8_M_hop_mixture"] = paired(rows, "C", "M")
    desc["C_vs_R5_D_warm_hop_curriculum"] = paired(rows, "C", "D")
    desc["CD_vs_R5_D"] = paired(rows, "CD", "D")
    desc["CD_vs_R7_JD2"] = paired(rows, "CD", "JD2")
    desc["CD_vs_I"] = paired(rows, "CD", "I")
    desc["ID_vs_I_start_without_curriculum"] = paired(rows, "ID", "I")
    desc["CD_vs_ID_curriculum_from_solving_start"] = paired(rows, "CD", "ID")
    ev4 = [x for x in rows if all(converged(x[a]) for a in ("C", "CD", "I", "ID"))]
    desc["two_by_two"] = {"n_all_four_converged": len(ev4),
                          "users": {"coconut_random": sum(x["C"] == "use" for x in ev4),
                                    "coconut_solving_start": sum(x["CD"] == "use" for x in ev4),
                                    "none_random (R7 I)": sum(x["I"] == "use" for x in ev4),
                                    "none_solving_start": sum(x["ID"] == "use" for x in ev4)}}
    desc["C9_vs_R4_hop_curriculum"] = paired(rows9, "C9", "R4")
    pooled = ([{"Co": x["C"], "none": x["I"], "R4": x["R4"]} for x in rows]
              + [{"Co": x["C9"], "none": x["N"], "R4": x["R4"]} for x in rows9])
    desc["pooled_C_C9_vs_no_curriculum"] = paired(pooled, "Co", "none")
    desc["pooled_C_C9_vs_R4_hop_curriculum"] = paired(pooled, "Co", "R4")
    desc["use_by_cell"] = {a: {c: dict(Counter(x[a] for x in rr if x["cell"] == c)) for c in sorted({x["cell"] for x in rr})}
                           for a, rr in (("C", rows), ("CD", rows), ("C9", rows9), ("ID", rows))}
    desc["pairs_C_R4"] = dict(sorted(Counter(f"{x['C']}|{x['R4']}" for x in rows).items()))
    desc["pairs_C_CD"] = dict(sorted(Counter(f"{x['C']}|{x['CD']}" for x in rows).items()))
    for a in arms:
        v = list(arms[a].values())
        if not v:
            continue
        d = {}
        if a == "ID":       # R7 arm I's protocol from CD's start: no Coconut stages
            stp = [r["curriculum_log"][-1]["steps"] for r in v]
            d["steps_to_criterion"] = {"median": float(np.median(stp)), "min": min(stp), "max": max(stp),
                                       "reached_criterion": f"{sum(r['curriculum_log'][-1]['mastered'] for r in v)}/{len(v)}"}
            d["first_converged_status_to_final"] = dict(sorted(Counter(
                f"{first_converged_status(r.get('main_isr_log', []))}->{st(r)}" for r in v).items()))
            d["users_first_logged_use_step"] = dict(sorted(Counter(
                str(first_use_step(r.get("main_isr_log", []))) for r in v if st(r) == "use").items()))
        else:
            _coconut_desc(d, v)
        d["end_of_curriculum_to_final"] = dict(sorted(Counter(f"{snap_st(r)}->{st(r)}" for r in v).items()))
        d["final_status"] = dict(Counter(st(r) for r in v))
        reads = Counter()
        for r in v:
            if st(r) == "use":
                j = j_star(r["isr"])
                reads[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
        d["cross_readout_users_jstar_by_mhat"] = dict(sorted(reads.items()))
        att = {}
        for lab in ("use", "bypass", "middle"):
            x = [eot_attn_to_x(r) for r in v if st(r) == lab]
            if x:
                att[lab] = {"n": len(x), "median": float(np.median(x))}
        d["eot_attention_to_x_maxhead"] = att
        if a in ("CD", "ID"):
            d["warm_start_acc_median"] = {t: float(np.median([r["warm_start_acc"][t] for r in v])) for t in ("T0", "Tk")}
        d["wallclock_s_median"] = float(np.median([r["wallclock_s"] for r in v]))
        desc[a] = d
    res["descriptive"] = desc
    return res


def _coconut_desc(d, v):
    """Stage-by-stage descriptives of a Coconut arm."""
    K = max(len(r["curriculum_log"]) for r in v)
    d["stage_steps_median"] = {str(s): float(np.median([r["curriculum_log"][s]["stage_steps"] for r in v
                                                        if len(r["curriculum_log"]) > s])) for s in range(K)}
    d["stages_mastered"] = f"{sum(all(e['mastered'] for e in r['curriculum_log']) for r in v)}/{len(v)}"
    d["curriculum_steps"] = {"median": float(np.median([r["curriculum_log"][-1]["steps"] for r in v])),
                             "max": max(r["curriculum_log"][-1]["steps"] for r in v)}
    d["stage0_written_accuracy_median"] = float(np.median([r["curriculum_log"][0]["acc_stage_format"] for r in v]))
    d["users_by_stage_end"] = {str(s): f"{sum(len(r['curriculum_log']) > s and stage_status(r['curriculum_log'][s]) == 'use' for r in v)}/"
                                       f"{sum(len(r['curriculum_log']) > s for r in v)}" for s in range(1, K)}
    d["first_use_stage_to_final"] = dict(sorted(Counter(f"{first_use_stage(r['curriculum_log'])}->{st(r)}" for r in v).items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r10"))
    for r in ("r4", "r5", "r7", "r8", "r9"):
        p.add_argument(f"--{r}", default=os.path.join(ROOT, f"results_{r}"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = analyze(a.root, a.r4, a.r5, a.r7, a.r8, a.r9)
    out = a.out or os.path.join(a.root, "analysis_r10.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for key in ("checks", "H10a", "H10b", "H10c", "S10"):
        print(key, json.dumps(res[key], indent=1))


if __name__ == "__main__":
    main()
