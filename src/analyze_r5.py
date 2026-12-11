"""Round 5 analysis (PREREG_R5.md). Every decision rule is a pure function, tested on synthetic data
in tests/test_analyze_r5.py before any R5 run exists.

Usage: python src/analyze_r5.py [--root results_r5] [--r4 results_r4]
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

USE, BYPASS = 0.7, 0.3
N_PERM = 10_000
PERM_SEED = 51


# ---------------------------------------------------------------- helpers
def status(isr_any, converged=True):
    if not converged:
        return "not_converged"
    if isr_any > USE:
        return "use"
    if isr_any < BYPASS:
        return "bypass"
    return "middle"


def isr_any(isr_dict):
    """isr_dict: {j: float} or {j: {"isr": float, ...}}."""
    vals = [v["isr"] if isinstance(v, dict) else v for v in isr_dict.values()]
    return max(vals)


def wilson(x, n, z=1.959963984540054):
    if n == 0:
        return [float("nan"), float("nan")]
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar_one_sided(b, c):
    """Exact one-sided McNemar: b = discordant pairs in the predicted direction, c = against.
    p = P(X >= b), X ~ Bin(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binom.sf(b - 1, n, 0.5))


# ---------------------------------------------------------------- arm A: init vs data order
def eta_sq(mats):
    """mats: list of 2-D arrays (rows = init seeds, cols = data seeds), entries 0/1 or nan.
    Returns pooled (eta2_init, eta2_data) = sum SS_rows / sum SS_tot, sum SS_cols / sum SS_tot,
    each a one-way decomposition on the classified entries of each cell."""
    ss_tot = ss_r = ss_c = 0.0
    for M in mats:
        M = np.asarray(M, float)
        ok = ~np.isnan(M)
        if ok.sum() < 2:
            continue
        mu = M[ok].mean()
        ss_tot += ((M[ok] - mu) ** 2).sum()
        for axis, acc in ((1, "r"), (0, "c")):
            n = ok.sum(axis)
            s = np.where(ok, M, 0).sum(axis)
            m = np.divide(s, n, out=np.full(n.shape, mu), where=n > 0)
            v = (n * (m - mu) ** 2).sum()
            if acc == "r":
                ss_r += v
            else:
                ss_c += v
    if ss_tot == 0:
        return float("nan"), float("nan")
    return ss_r / ss_tot, ss_c / ss_tot


def _shuffle_within(M, axis, rng):
    """Permute the classified entries of M within each column (axis=0: breaks the row/init link)
    or within each row (axis=1: breaks the column/data link)."""
    M = np.array(M, float)
    if axis == 1:
        return _shuffle_within(M.T, 0, rng).T
    for j in range(M.shape[1]):
        idx = np.where(~np.isnan(M[:, j]))[0]
        M[idx, j] = M[rng.permutation(idx), j]
    return M


def perm_test(mats, n_perm=N_PERM, seed=PERM_SEED):
    """One-sided permutation p-values for eta2_init and eta2_data."""
    e_i, e_d = eta_sq(mats)
    rng = np.random.default_rng(seed)
    ge_i = ge_d = 0
    for _ in range(n_perm):
        pi, _ = eta_sq([_shuffle_within(M, 0, rng) for M in mats])
        _, pd = eta_sq([_shuffle_within(M, 1, rng) for M in mats])
        ge_i += pi >= e_i - 1e-12
        ge_d += pd >= e_d - 1e-12
    return {"eta2_init": e_i, "eta2_data": e_d,
            "p_init": (1 + ge_i) / (1 + n_perm), "p_data": (1 + ge_d) / (1 + n_perm)}


def decide_A(res, n_classified, n_cells_ok):
    """H5a outcome category (PREREG_R5.md, arm A)."""
    if n_classified < 55 or n_cells_ok < 2:
        return "not evaluable"
    ei, ed, pi, pd = res["eta2_init"], res["eta2_data"], res["p_init"], res["p_data"]
    if pi < 0.01 and ei >= 0.5 and ed < 0.25:
        return "initialisation decides"
    if pd < 0.01 and ed >= 0.5 and ei < 0.25:
        return "data order decides"
    if pi < 0.01 and pd < 0.01:
        return "both matter"
    if pi >= 0.05 and pd >= 0.05:
        return "neither alone"
    return "partial: " + ("initialisation" if pi < pd else "data order") + " matters, not decisive"


# ---------------------------------------------------------------- arm B: long push
def decide_B(n_changed, n):
    if n < 12:
        return "not evaluable"
    if n_changed <= 2:
        return "settled"
    if n_changed >= 5:
        return "not settled"
    return "partly settled"


# ---------------------------------------------------------------- arm C: stage boundaries
def decide_C1(n_bypass, n):
    if n < 50:
        return "not evaluable"
    s = n_bypass / n
    return "holds" if s >= 0.90 else ("fails" if s < 0.75 else "inconclusive")


def decide_C2(n_agree, n):
    if n < 40:
        return "not evaluable"
    s = n_agree / n
    return "split by stage 2" if s >= 0.85 else ("split later" if s < 0.70 else "inconclusive")


# ---------------------------------------------------------------- arm D: warm start
def decide_D(n_use, n, p_mcnemar):
    if n < 30:
        return "not evaluable"
    s = n_use / n
    if s <= 0.10 and p_mcnemar < 0.05:
        return "supported"
    if s >= 0.30:
        return "falsified"
    return "partial"


# ---------------------------------------------------------------- arm E: hard cells
def decide_E(n_use, n):
    if n < 15:
        return "not evaluable"
    s = n_use / n
    return "holds" if s >= 0.90 else ("fails" if s < 0.70 else "inconclusive")


# ---------------------------------------------------------------- arm F: what the thought is read as
def j_star(isr_same):
    """Thought with the highest same-function ISR (ties: smallest j)."""
    items = sorted(((int(j), v) for j, v in isr_same.items()), key=lambda t: (-t[1], t[0]))
    return items[0][0]


def readout_class(m_hat):
    if m_hat is None:
        return "unclassified"
    return "start node" if m_hat == 0 else "computed node"


def decide_F(n_computed, n_start, n):
    if n < 40:
        return "not evaluable"
    if n_start / n >= 0.50:
        return "falsified"
    if n_computed / n >= 0.80:
        return "holds"
    return "inconclusive"


# ---------------------------------------------------------------- loading
def load_runs(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        out[r["name"]] = r
    return out


def r4_runs(r4):
    out = {}
    for f in glob.glob(os.path.join(r4, "runs", "*.json")):
        r = json.load(open(f))
        c = r["config"]
        out[(c["L"], c["kstar"], c["cond"], c["seed"])] = r
    return out


# ---------------------------------------------------------------- analysis
def analyze(root, r4dir):
    import grid_r5 as G
    R4 = r4_runs(r4dir)
    res = {"checks": {}}
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("A", "B", "D", "E")}
    cross = load_runs(os.path.join(root, "F_cross_r4"))
    expected = Counter(j[0] for j in G.jobs(root, r4dir))
    res["checks"]["runs"] = {a: {"expected": expected[a], "found": len(arms[a])} for a in arms}
    res["checks"]["runs"]["F"] = {"expected": 240, "found": len(cross)}
    lat = [r for a in arms.values() for r in a.values() if r["config"]["cond"] == "latent"]
    res["checks"]["identity_patch_bitwise"] = f"{sum(r['identity_patch']['bitwise_equal'] for r in lat)}/{len(lat)}"

    # ---- A
    A = arms["A"]
    mats, steps = [], defaultdict(list)
    per_cell = {}
    n_class = 0
    n_cells_ok = 0
    for L, k in G.A_CELLS:
        M = np.full((len(G.A_SEEDS), len(G.A_SEEDS)), np.nan)
        counts = Counter()
        for ii, i in enumerate(G.A_SEEDS):
            for dd, d in enumerate(G.A_SEEDS):
                r = A.get(f"L{L}_k{k}_latent_s{d}_i{i}")
                if r is None:
                    counts["missing"] += 1
                    continue
                st = status(isr_any(r["isr"]), r["converged"])
                counts[st] += 1
                if st in ("use", "bypass"):
                    M[ii, dd] = 1.0 if st == "use" else 0.0
                    steps[(L, k)].append((r["curriculum_log"][-1]["steps"], st))
        mats.append(M)
        c = int((~np.isnan(M)).sum())
        n_class += c
        n_cells_ok += c >= 17
        per_cell[f"L{L}k{k}"] = {"counts": dict(counts), "matrix_rows_init_cols_data": M.tolist(),
                                 "row_use_share": np.nanmean(M, 1).round(3).tolist(),
                                 "col_use_share": np.nanmean(M, 0).round(3).tolist()}
    if n_class:
        pt = perm_test(mats)
        res["A"] = {"per_cell": per_cell, **pt, "n_classified": n_class, "n_cells_with_17": n_cells_ok,
                    "null_expectation": "about 4/24 = 0.17 for each eta2 on a full 5x5 cell",
                    "verdict": decide_A(pt, n_class, n_cells_ok)}
        rel_u, rel_b = [], []
        for cell, lst in steps.items():
            med = np.median([s for s, _ in lst])
            rel_u += [s / med for s, st in lst if st == "use"]
            rel_b += [s / med for s, st in lst if st == "bypass"]
        if rel_u and rel_b:
            mw = stats.mannwhitneyu(rel_u, rel_b, alternative="less")
            res["A"]["S5_curriculum"] = {"median_rel_users": float(np.median(rel_u)),
                                         "median_rel_bypassers": float(np.median(rel_b)),
                                         "p_one_sided": float(mw.pvalue), "holds": bool(mw.pvalue < 0.05)}

    # ---- B
    B = arms["B"]
    if B:
        rows, n_changed, det = [], 0, []
        for name, r in sorted(B.items()):
            c = r["config"]
            r4 = R4[(c["L"], c["kstar"], "latent", c["seed"])]
            s_snap = status(r["snapshot"]["isr_max"], r["snapshot"]["converged"])
            s_end = status(isr_any(r["isr"]), r["converged"])
            traj = [r["snapshot"]["isr_max"]] + [isr_any(e["isr"]) for e in r["extra_isr_log"]]
            same = (r["snapshot"]["isr"] == r4["snapshot"]["isr"]
                    and r["snapshot"]["acc_at_kstar"] == r4["snapshot"]["acc_at_kstar"]
                    and r["curriculum_log"][-1]["steps"] == r4["snapshot"]["curriculum_steps"])
            det.append(same)
            n_changed += s_snap != s_end
            rows.append({"name": name, "snapshot": s_snap, "end": s_end, "isr_any_trajectory": traj,
                         "acc_end": r["acc_at_kstar"], "matches_r4_snapshot": same})
        a = np.array([x["isr_any_trajectory"][0] for x in rows])
        b = np.array([isr_any(B[x["name"]]["isr"]) for x in rows])
        res["B"] = {"runs": rows, "n": len(rows), "n_changed": n_changed,
                    "verdict": decide_B(n_changed, len(rows)),
                    "determinism_matches_r4": f"{sum(det)}/{len(det)}",
                    "mean_isr_change": float((b - a).mean()),
                    "wilcoxon_p": float(stats.wilcoxon(b, a).pvalue) if np.any(b != a) else 1.0}

    # ---- C (stage boundaries), primary data: arm A
    n1 = b1 = n2 = agree = 0
    trans = Counter()
    for r in A.values():
        log = r["curriculum_log"]
        if not log or "isr" not in log[0] or not log[0]["mastered"]:
            continue
        n1 += 1
        b1 += isr_any(log[0]["isr"]) < BYPASS
        if len(log) >= 2 and r["converged"] and log[1]["mastered"]:
            s2 = status(isr_any(log[1]["isr"]))
            s_end = status(isr_any(r["isr"]), r["converged"])
            trans[(s2, s_end)] += 1
            if s2 != "middle" and s_end in ("use", "bypass"):
                n2 += 1
                agree += s2 == s_end
    desc = {}
    for arm in ("B", "D", "E"):
        cnt = Counter()
        for r in arms[arm].values():
            for e in r["curriculum_log"]:
                if "isr" in e:
                    cnt[(e["stage_kmax"], status(isr_any(e["isr"])))] += 1
        desc[arm] = {f"stage{k}_{s}": v for (k, s), v in sorted(cnt.items())}
    res["C"] = {"C1_stage1_bypass": f"{b1}/{n1}", "C1_share": b1 / n1 if n1 else None,
                "C1_wilson": wilson(b1, n1), "C1_verdict": decide_C1(b1, n1),
                "C2_agree": f"{agree}/{n2}", "C2_share": agree / n2 if n2 else None,
                "C2_wilson": wilson(agree, n2), "C2_verdict": decide_C2(agree, n2),
                "stage2_to_end_transitions": {f"{a}->{b}": v for (a, b), v in sorted(trans.items())},
                "descriptive_other_arms": desc}

    # ---- D
    D = arms["D"]
    if D:
        n = use = warm_only = scratch_only = snap_n = snap_use = 0
        per = defaultdict(Counter)
        for name, r in D.items():
            c = r["config"]
            if not r["converged"]:
                per[f"L{c['L']}k{c['kstar']}"]["not_converged"] += 1
                continue
            r4 = R4[(c["L"], c["kstar"], "latent", c["seed"])]
            w = isr_any(r["isr"]) > USE
            s = r4["converged"] and isr_any(r4["isr"]) > USE          # same protocol, same point
            snap_n += r["snapshot"]["converged"]
            snap_use += r["snapshot"]["converged"] and r["snapshot"]["isr_max"] > USE
            n += 1
            use += w
            warm_only += w and not s
            scratch_only += s and not w
            per[f"L{c['L']}k{c['kstar']}"][status(isr_any(r["isr"]))] += 1
        p = mcnemar_one_sided(scratch_only, warm_only)
        res["D"] = {"n": n, "use": use, "share": use / n if n else None, "wilson": wilson(use, n),
                    "scratch_use_same_seeds": use - warm_only + scratch_only,
                    "discordant_scratch_only": scratch_only, "discordant_warm_only": warm_only,
                    "mcnemar_p_one_sided": p, "per_cell": {k: dict(v) for k, v in per.items()},
                    "end_of_curriculum_use": f"{snap_use}/{snap_n}",
                    "warm_start_acc_median": {T: float(np.median([r["warm_start_acc"][T] for r in D.values()]))
                                              for T in ("T0", "Tk")},
                    "verdict": decide_D(use, n, p)}

    # ---- E
    E = arms["E"]
    if E:
        cells = {}
        for L, k in G.E_CELLS:
            base = [r for r in E.values() if r["config"]["L"] == L and r["config"]["kstar"] == k
                    and r["config"]["cond"] == "baseline"]
            latr = [r for r in E.values() if r["config"]["L"] == L and r["config"]["kstar"] == k
                    and r["config"]["cond"] == "latent"]
            if not base:
                continue
            b = float(np.mean([r["acc_at_kstar"] for r in base]))
            zone = "P" if b >= 0.999 else ("N" if b >= 0.99 else "B")
            conv = [r for r in latr if r["converged"]]
            cells[f"L{L}k{k}"] = {"b_final": b, "b_snapshot": float(np.mean([r["snapshot"]["acc_at_kstar"] for r in base])),
                                  "zone": zone, "n_latent_converged": len(conv),
                                  "use": sum(isr_any(r["isr"]) > USE for r in conv),
                                  "bypass": sum(isr_any(r["isr"]) < BYPASS for r in conv)}
        zb = [v for v in cells.values() if v["zone"] == "B"]
        nu, nn = sum(v["use"] for v in zb), sum(v["n_latent_converged"] for v in zb)
        res["E"] = {"cells": cells, "zoneB_use": f"{nu}/{nn}", "share": nu / nn if nn else None,
                    "wilson": wilson(nu, nn), "verdict": decide_E(nu, nn)}

    # ---- F
    if cross:
        cls, cls_wo, tab, byp_A, reload_ok = Counter(), Counter(), Counter(), [], 0
        for name, r in cross.items():
            reload_ok += r["reload_exact"]
            key = (r["config"]["L"], r["config"]["kstar"], "latent", r["config"]["seed"])
            r4 = R4[key]
            if not r4["converged"]:
                continue
            a = isr_any(r4["isr"])
            if a > USE:
                j = j_star(r4["isr"])
                m = r["isr_cross"][str(j)]["m_hat"]
                cls[readout_class(m)] += 1
                if (key[0], key[1]) != (4, 3):       # sensitivity: without the partly seen cell
                    cls_wo[readout_class(m)] += 1
                tab[(j, m)] += 1
            elif a < BYPASS:
                byp_A.append(min(v["shares"]["A"] for v in r["isr_cross"].values()))
        n = sum(cls.values())
        res["F"] = {"reload_exact": f"{reload_ok}/{len(cross)}", "n_users": n, "classes": dict(cls),
                    "computed_share": cls["computed node"] / n if n else None,
                    "start_share": cls["start node"] / n if n else None,
                    "jstar_by_mhat": {f"j{j}_m{m}": v for (j, m), v in sorted(tab.items(), key=str)},
                    "bypassers_min_A_share_median": float(np.median(byp_A)) if byp_A else None,
                    "verdict": decide_F(cls["computed node"], cls["start node"], n),
                    "without_L4k3": {"n_users": sum(cls_wo.values()), "classes": dict(cls_wo),
                                     "verdict": decide_F(cls_wo["computed node"], cls_wo["start node"],
                                                         sum(cls_wo.values()))}}
    # descriptive: the same readout for every R5 latent user
    r5c = {}
    for arm in ("A", "B", "D", "E"):
        cnt = Counter()
        for r in arms[arm].values():
            if r["config"]["cond"] != "latent" or not r["converged"] or "isr_cross" not in r:
                continue
            if isr_any(r["isr"]) > USE:
                cnt[readout_class(r["isr_cross"][str(j_star(r["isr"]))]["m_hat"])] += 1
        r5c[arm] = dict(cnt)
    res["F_r5_runs_descriptive"] = r5c
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "results_r5"))
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    a = p.parse_args()
    res = analyze(a.root, a.r4)
    with open(os.path.join(a.root, "analysis_r5.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for arm in ("checks", "A", "B", "C", "D", "E", "F"):
        if arm in res:
            v = res[arm]
            short = {k: v[k] for k in v if k not in ("per_cell", "runs", "matrix_rows_init_cols_data")}
            print(arm, json.dumps(short, default=str)[:1500])


if __name__ == "__main__":
    main()
