"""Round 7 analysis (PREREG_R7.md). Every decision rule is a pure function, tested on synthetic data in
tests/test_analyze_r7.py before any R7 run exists.

Usage: python src/analyze_r7.py [--root results_r7] [--r4 results_r4] [--r5 results_r5] [--r6 results_r6]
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

from analyze_r5 import (USE, BYPASS, status, isr_any, wilson, mcnemar_one_sided,  # noqa: E402,F401
                        j_star, load_runs, r4_runs)
import grid_r7 as G  # noqa: E402

CONVERGE = 0.95
MIN_PAIRS = 30            # H7a, H7b
MIN_S7 = 20               # S7
SOLVED = 0.999            # a cell is solved without thoughts when its mean no-thought accuracy is >= this
H7A_SUPPORT, H7A_FALSIFY = 0.50, 0.15
S7_HOLDS, S7_FAILS = 0.20, 0.05


# ---------------------------------------------------------------- decision rules
def decide_H7a(n_t, n_d, n, p):
    """H7a: after a phase in which both routes work, the route learned first still decides use.
    n_t, n_d: released runs using a thought among n evaluable seeds, from the thought-first (JT) and the
    direct-first (JD) start; p: exact one-sided McNemar, JT more users than JD."""
    if n < MIN_PAIRS:
        return "not evaluable"
    d = (n_t - n_d) / n
    if d >= H7A_SUPPORT and p < 0.05:
        return "supported"
    if d < H7A_FALSIFY:
        return "falsified"
    return "partial"


def decide_H7b(n_i, n_r4, n, p):
    """H7b: without the curriculum, more runs use a thought than with it (same seeds).
    n_i, n_r4: users among n seeds where both runs converged; p: exact one-sided McNemar, I more than R4."""
    if n < MIN_PAIRS:
        return "not evaluable"
    if n_i <= n_r4:
        return "falsified"
    if p < 0.05:
        return "supported"
    return "inconclusive"


def decide_S7(n_use, n):
    """S7: without the curriculum, thoughts are still used where they are not needed (cells solved by the
    no-thought model trained the same way)."""
    if n < MIN_S7:
        return "not evaluable"
    share = n_use / n
    if share >= S7_HOLDS:
        return "holds"
    if share < S7_FAILS:
        return "fails"
    return "inconclusive"


def mixed_ok(r):
    """J1 manipulation check: at the end of the mixed phase both forced routes work at k*."""
    return bool(r is not None and r["mix_check"]["erase"] >= CONVERGE and r["mix_check"]["block"] >= CONVERGE)


def st(r):
    return status(isr_any(r["isr"]), r["converged"]) if r else "missing"


def eot_attn_to_x(r):
    return max(v["EOT"] for v in r["attn_to_x_maxhead"].values())


def converged(x):
    return x not in ("missing", "not_converged")


def mcnemar(rows, a, b):
    """Users in a, users in b, discordant counts and one-sided p (a more than b)."""
    na = sum(x[a] == "use" for x in rows)
    nb = sum(x[b] == "use" for x in rows)
    ab = sum(x[a] == "use" and x[b] != "use" for x in rows)
    ba = sum(x[b] == "use" and x[a] != "use" for x in rows)
    return na, nb, ab, ba, mcnemar_one_sided(ab, ba)


def trajectory(log):
    """Status at every logged main-phase step (accuracy at k* below 0.95 counts as not converged)."""
    return [status(isr_any(e["isr"]), e["acc"] >= CONVERGE) for e in log]


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir, r5dir, r6dir):
    R4 = r4_runs(r4dir)
    subs = ("I", "IB") + tuple(f"J{s}{p}" for s in G.STARTS for p in (1, 2))
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in subs}
    D = load_runs(os.path.join(r5dir, "D", "runs")) if r5dir else {}
    R6 = {a: load_runs(os.path.join(r6dir, a, "runs")) for a in ("G2", "H")} if r6dir else {"G2": {}, "H": {}}
    res = {"checks": {"runs": {a: {"expected": 36, "found": len(v)} for a, v in arms.items()}}}
    lat = [r for a, v in arms.items() if a != "IB" for r in v.values()]
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in lat)}/{len(lat)}"
    res["checks"]["no_curriculum"] = all(r["config"]["no_curriculum"] == G.NOCUR and len(r["curriculum_log"]) == 1
                                         for a in ("I", "IB") for r in arms[a].values())
    res["checks"]["mixed_only_in_J1"] = all(r["config"]["mix_routes"] == a.endswith("1") and a.startswith("J")
                                            for a in subs if a.startswith("J") for r in arms[a].values())
    res["checks"]["block_off_everywhere"] = all(not r["config"]["block_start"] for r in lat)

    rows = []
    for L, k in G.CELLS:
        for s in G.SEEDS:
            x = {"cell": f"L{L}k{k}", "seed": s,
                 "I": st(arms["I"].get(G.i_name(L, k, s))),
                 "IB_acc": (arms["IB"].get(G.i_name(L, k, s, "baseline")) or {}).get("acc_at_kstar"),
                 "R4": st(R4.get((L, k, "latent", s))), "D": st(D.get(f"L{L}_k{k}_latent_s{s}_warm")),
                 "H": st(R6["H"].get(f"L{L}_k{k}_latent_s{s}_control")),
                 "G2": st(R6["G2"].get(f"L{L}_k{k}_latent_s{s}_released"))}
            for sp in G.STARTS:
                j1 = arms[f"J{sp}1"].get(G.j1_name(L, k, s, sp))
                j2 = arms[f"J{sp}2"].get(G.j2_name(L, k, s, sp))
                x[f"J{sp}1"], x[f"J{sp}1_ok"], x[f"J{sp}2"] = st(j1), mixed_ok(j1), st(j2)
                x[f"J{sp}2_isr_any"] = isr_any(j2["isr"]) if j2 else None
            rows.append(x)
    res["runs"] = rows

    # ---- manipulation check (J1)
    res["manipulation"] = {}
    for sp in G.STARTS:
        j1 = list(arms[f"J{sp}1"].values())
        res["manipulation"][f"J{sp}1"] = {
            "passed": f"{sum(mixed_ok(r) for r in j1)}/{len(j1)}",
            "erase_acc_min": min((r["mix_check"]["erase"] for r in j1), default=None),
            "block_acc_min": min((r["mix_check"]["block"] for r in j1), default=None)}

    # ---- H7a: JT vs JD after the mixed phase
    ev = [x for x in rows if x["JT1_ok"] and x["JD1_ok"] and converged(x["JT2"]) and converged(x["JD2"])]
    nt, nd, td, dt, p = mcnemar(ev, "JT2", "JD2")
    n = len(ev)
    res["H7a"] = {"n_evaluable": n, "JT2_use": nt, "JD2_use": nd,
                  "share_JT2": nt / n if n else None, "share_JD2": nd / n if n else None,
                  "difference": (nt - nd) / n if n else None,
                  "wilson_JT2": wilson(nt, n), "wilson_JD2": wilson(nd, n),
                  "discordant_JT_only": td, "discordant_JD_only": dt, "mcnemar_p_one_sided": p,
                  "verdict": decide_H7a(nt, nd, n, p),
                  "excluded": {"JT1_failed_check": sum(not x["JT1_ok"] for x in rows),
                               "JD1_failed_check": sum(not x["JD1_ok"] for x in rows),
                               "JT2_not_converged_or_missing": sum(not converged(x["JT2"]) for x in rows),
                               "JD2_not_converged_or_missing": sum(not converged(x["JD2"]) for x in rows)}}

    # ---- H7b: no curriculum vs R4, same seeds
    ev = [x for x in rows if converged(x["I"]) and converged(x["R4"])]
    ni, nr, ir, ri, p = mcnemar(ev, "I", "R4")
    res["H7b"] = {"n_evaluable": len(ev), "I_use": ni, "R4_use": nr, "discordant_I_only": ir, "discordant_R4_only": ri,
                  "mcnemar_p_one_sided": p, "share_I": ni / len(ev) if ev else None,
                  "share_R4": nr / len(ev) if ev else None, "wilson_I": wilson(ni, len(ev)),
                  "verdict": decide_H7b(ni, nr, len(ev), p),
                  "excluded": {"I_not_converged_or_missing": sum(not converged(x["I"]) for x in rows),
                               "R4_not_converged_or_missing": sum(not converged(x["R4"]) for x in rows)}}

    # ---- S7: use where not needed, without the curriculum
    cell_b = {}
    for L, k in G.CELLS:
        accs = [x["IB_acc"] for x in rows if x["cell"] == f"L{L}k{k}" and x["IB_acc"] is not None]
        cell_b[f"L{L}k{k}"] = {"b_mean": float(np.mean(accs)) if accs else None, "n": len(accs),
                               "solved": bool(len(accs) == len(G.SEEDS) and np.mean(accs) >= SOLVED)}
    sv = [x for x in rows if cell_b[x["cell"]]["solved"] and converged(x["I"])]
    nu = sum(x["I"] == "use" for x in sv)
    res["S7"] = {"no_thought_accuracy_by_cell": cell_b, "n": len(sv), "use": nu,
                 "share": nu / len(sv) if sv else None, "wilson": wilson(nu, len(sv)), "verdict": decide_S7(nu, len(sv))}

    # ---- descriptive
    cols = ("R4", "D", "H", "G2", "I", "JT1", "JD1", "JS1", "JT2", "JD2", "JS2")
    desc = {"use_by_cell": {c: {a: sum(x[a] == "use" for x in rows if x["cell"] == c) for a in cols}
                            for c in sorted({x["cell"] for x in rows})},
            "use_total": {a: sum(x[a] == "use" for x in rows) for a in cols},
            "status_counts": {a: dict(Counter(x[a] for x in rows)) for a in cols}}
    desc["JS2_use_among_JS1_passing"] = {"n": sum(x["JS1_ok"] and converged(x["JS2"]) for x in rows),
                                         "use": sum(x["JS1_ok"] and x["JS2"] == "use" for x in rows)}
    for sp in G.STARTS:
        ws = [r["warm_start_acc"] for r in arms[f"J{sp}2"].values() if "warm_start_acc" in r]
        if ws:
            desc[f"J{sp}2_loaded_model_acc_median"] = {t: float(np.median([w[t] for w in ws]))
                                                      for t in ("T0", "Tk", "Tk_blocked", "Tk_erased")}
        j1 = list(arms[f"J{sp}1"].values())
        if j1:
            desc[f"J{sp}1_curriculum_steps_median"] = float(np.median([r["curriculum_log"][-1]["steps"] for r in j1]))
        sw = Counter(f"{x[f'J{sp}1']}->{x[f'J{sp}2']}" for x in rows)
        desc[f"J{sp}_mixed_to_released_status"] = dict(sorted(sw.items()))
    for a in ("I", "IB"):
        v = list(arms[a].values())
        if v:
            desc[f"{a}_steps_to_criterion_median"] = float(np.median([r["curriculum_log"][-1]["steps"] for r in v]))
            desc[f"{a}_reached_criterion"] = f"{sum(r['curriculum_log'][-1]['mastered'] for r in v)}/{len(v)}"
            desc[f"{a}_converged"] = f"{sum(r['converged'] for r in v)}/{len(v)}"
    tr = Counter()
    for r in arms["I"].values():
        t = trajectory(r.get("main_isr_log", []))
        conv = [s for s in t if s != "not_converged"]
        tr[f"{conv[0] if conv else 'never_converged'}->{st(r)}"] += 1
    desc["I_first_converged_status_to_final"] = dict(sorted(tr.items()))
    reads = {}
    for a in ("I", "JT2", "JD2", "JS2"):
        cnt = Counter()
        for r in arms[a].values():
            if r["converged"] and isr_any(r["isr"]) > USE:
                j = j_star(r["isr"])
                cnt[f"j{j}_m{r['isr_cross'][str(j)]['m_hat']}"] += 1
        reads[a] = dict(sorted(cnt.items()))
    desc["cross_readout_users_jstar_by_mhat"] = reads
    att = {}
    for a in ("I", "JT2", "JD2", "JS2"):
        for lab in ("use", "bypass"):
            v = [eot_attn_to_x(r) for r in arms[a].values() if st(r) == lab]
            if v:
                att[f"{a}_{lab}"] = {"n": len(v), "median": float(np.median(v))}
    desc["eot_attention_to_x_maxhead"] = att
    res["descriptive"] = desc
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r7"))
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--r5", default=os.path.join(ROOT, "results_r5"))
    p.add_argument("--r6", default=os.path.join(ROOT, "results_r6"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = analyze(a.root, a.r4, a.r5, a.r6)
    out = a.out or os.path.join(a.root, "analysis_r7.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for key in ("checks", "manipulation", "H7a", "H7b", "S7"):
        print(key, json.dumps(res[key], indent=1))
    print("use_total", res["descriptive"]["use_total"])


if __name__ == "__main__":
    main()
