"""Analysis of round 11 (PREREG_R11.md): GPT-2 with Coconut on ProsQA. Implements the preregistered
rules and writes results_r11/analysis_r11.json.

Definitions (per run, from its record):
  trained     forced-choice accuracy on the 500 test problems >= 0.60, and for thought models at least
              100 swap pairs whose clean runs are both right
  ISR_j       share of those pairs whose patched base run prefers the donor's option, thought j
  ISR_any     max over j = 1..6
  status      use if ISR_any > 0.7, bypass if < 0.3, middle otherwise (thought arms only)
  acc_gen     greedy exact-match accuracy on the 500 test problems (Coconut's metric)

Usage: python src/analyze_r11.py [--root results_r11]
"""
import argparse
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from r11_coconut import ARMS, SEEDS  # noqa: E402

USE, BYPASS = 0.7, 0.3
TRAINED_ACC, MIN_PAIRS = 0.60, 100
MIN_SEEDS = 8
WAVE1, WAVE2 = ["PB", "SB", "PC"], ["PD", "PN", "SC", "SN"]


# --------------------------------------------------------------------------------------- helpers

def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def binom_tail(b, n):
    """P(X >= b), X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0


def mcnemar_one_sided(b, c):
    """Exact one-sided test that the first condition has more users: b seeds use only in the
    first, c only in the second."""
    return binom_tail(b, b + c)


def mcnemar_two_sided(b, c):
    n = b + c
    return min(1.0, 2 * binom_tail(max(b, c), n)) if n else 1.0


def load(root):
    recs = {}
    for arm in ARMS:
        recs[arm] = {}
        for s in SEEDS:
            p = os.path.join(root, arm, f"{arm}_s{s}.json")
            if os.path.exists(p):
                with open(p) as f:
                    recs[arm][s] = json.load(f)
    return recs


def thought_arm(arm):
    return ARMS[arm]["schedule"] != "nothought"


def trained(rec):
    if rec is None or rec.get("acc_choice", 0) < TRAINED_ACC:
        return False
    if rec["schedule"] == "nothought":
        return True
    return rec["swap"]["n_both_correct"] >= MIN_PAIRS


def status(rec):
    x = rec["swap"]["isr_any"]
    return "use" if x > USE else "bypass" if x < BYPASS else "middle"


def paired(recs, x, y):
    """Seeds at which both arms' runs are trained; per seed, whether each uses a thought."""
    seeds = [s for s in SEEDS if trained(recs[x].get(s)) and trained(recs[y].get(s))]
    ux = [status(recs[x][s]) == "use" for s in seeds]
    uy = [status(recs[y][s]) == "use" for s in seeds]
    only_x = sum(a and not b for a, b in zip(ux, uy))
    only_y = sum(b and not a for a, b in zip(ux, uy))
    return {"seeds": seeds, "n": len(seeds), "users_" + x: sum(ux), "users_" + y: sum(uy),
            "only_" + x: only_x, "only_" + y: only_y}


def median(xs):
    return statistics.median(xs) if xs else None


# ------------------------------------------------------------------------------------ decisions

def s11(recs):
    """Replication of Coconut's accuracy, and the gate before wave 2."""
    runs = [recs["PC"].get(s) for s in SEEDS]
    done = [r for r in runs if r is not None]
    n_hit = sum(r["acc_gen"] >= 0.90 for r in done)
    out = {"n_finished": len(done), "n_acc_ge_0.90": n_hit,
           "acc_gen": [r["acc_gen"] for r in done]}
    if len(done) < len(SEEDS):
        out["outcome"] = "incomplete"
    elif n_hit >= 8:
        out["outcome"] = "replicated"
    elif n_hit <= 4:
        out["outcome"] = "not replicated"
    else:
        out["outcome"] = "partial"
    out["wave2_allowed"] = out["outcome"] in ("replicated", "partial")
    return out


def plateau(runs):
    """Median over runs of the change in validation accuracy from epoch 40 to epoch 50."""
    d = []
    for r in runs:
        v = {e["epoch"]: e["acc_gen"] for e in r["train"]["valid"]}
        if 40 in v and 50 in v:
            d.append(v[50] - v[40])
    return median(d)


def n11(recs, start):
    """Need, for one start: the no-thought arm against the curriculum arm of the same start."""
    b, c = ("PB", "PC") if start == "P" else ("SB", "SC")
    rb = [r for r in recs[b].values()]
    rc = [r for r in recs[c].values()]
    mb, mc = median([r["acc_gen"] for r in rb]), median([r["acc_gen"] for r in rc])
    out = {"nothought_arm": b, "coconut_arm": c, "n_nothought": len(rb), "n_coconut": len(rc),
           "median_acc_nothought": mb, "median_acc_coconut": mc,
           "nothought_valid_gain_40_to_50": plateau(rb)}
    if len(rb) < MIN_SEEDS or len(rc) < MIN_SEEDS:
        out["outcome"] = "not evaluable"
        return out
    if mb >= 0.95:
        out["outcome"] = "no-thought solves"
    elif mb < 0.90 and mc - mb >= 0.05:
        out["outcome"] = "no-thought falls short"
    else:
        out["outcome"] = "unclear"
    g = out["nothought_valid_gain_40_to_50"]
    out["provisional_still_improving"] = g is not None and g >= 0.02
    return out


def h11a(recs, need_p):
    """Primary: does Coconut's curriculum create use in pretrained GPT-2? PC against PN."""
    p = paired(recs, "PC", "PN")
    out = dict(p)
    n = p["n"]
    out["share_PC"] = p["users_PC"] / n if n else None
    out["share_PN"] = p["users_PN"] / n if n else None
    out["wilson_PC"], out["wilson_PN"] = wilson(p["users_PC"], n), wilson(p["users_PN"], n)
    out["p_PC_more"] = mcnemar_one_sided(p["only_PC"], p["only_PN"])
    out["p_PN_more"] = mcnemar_one_sided(p["only_PN"], p["only_PC"])
    if n < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif out["share_PC"] >= 0.6 and out["p_PC_more"] < 0.05:
        out["outcome"] = "creates use"
    elif out["share_PN"] >= 0.6 and out["p_PN_more"] < 0.05:
        out["outcome"] = "reduces use"
    elif abs(p["users_PC"] - p["users_PN"]) <= 1:
        out["outcome"] = "no difference"
    else:
        out["outcome"] = "partial"
    out["account_prediction"] = {"no-thought falls short": "no difference",
                                 "no-thought solves": "creates use"}.get(need_p, None)
    return out


def h11b(recs, need_p):
    """Does a start from the trained no-thought model (PB) block use under the curriculum? PD vs PC."""
    p = paired(recs, "PC", "PD")
    out = dict(p)
    out["p_PC_more"] = mcnemar_one_sided(p["only_PC"], p["only_PD"])
    if p["n"] < MIN_SEEDS or p["users_PC"] < 5:
        out["outcome"] = "not evaluable"
    elif p["users_PD"] <= 2 and out["p_PC_more"] < 0.05:
        out["outcome"] = "route persists"
    elif p["users_PD"] >= p["users_PC"] - 1:
        out["outcome"] = "route does not persist"
    else:
        out["outcome"] = "partial"
    out["account_prediction"] = {"no-thought solves": "route persists",
                                 "no-thought falls short": "route does not persist"}.get(need_p, None)
    return out


def h11c(recs):
    """Does pretraining change use under the curriculum? PC against SC, two-sided."""
    p = paired(recs, "PC", "SC")
    out = dict(p)
    out["p_two_sided"] = mcnemar_two_sided(p["only_PC"], p["only_SC"])
    if p["n"] < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif out["p_two_sided"] < 0.05:
        out["outcome"] = "pretraining reduces use" if p["only_SC"] > p["only_PC"] else "pretraining increases use"
    else:
        out["outcome"] = "no detectable difference"
    return out


# ---------------------------------------------------------------------------------- description

def describe_arm(recs, arm):
    runs = [recs[arm][s] for s in SEEDS if s in recs[arm]]
    out = {"n_finished": len(runs), "n_trained": sum(trained(r) for r in runs),
           "acc_gen": [r["acc_gen"] for r in runs], "acc_choice": [r["acc_choice"] for r in runs],
           "acc_choice_partners": [r["acc_choice_partners"] for r in runs],
           "median_acc_gen": median([r["acc_gen"] for r in runs])}
    if thought_arm(arm):
        tr = [r for r in runs if trained(r)]
        out["status"] = {s: status(recs[arm][s]) for s in SEEDS if s in recs[arm] and trained(recs[arm][s])}
        out["counts"] = {k: sum(v == k for v in out["status"].values()) for k in ("use", "middle", "bypass")}
        out["isr_any"] = {s: recs[arm][s]["swap"]["isr_any"] for s in SEEDS if s in recs[arm]}
        out["j_star"] = {s: recs[arm][s]["swap"]["j_star"] for s in SEEDS if s in recs[arm]}
        out["mean_isr_by_thought"] = {
            j: statistics.mean(r["swap"]["per_thought"][j]["isr"] for r in tr) if tr else None
            for j in map(str, range(1, 7))}
        out["mean_ablation_by_thought"] = {
            j: statistics.mean(r["ablations"][j] for r in tr) if tr else None
            for j in list(map(str, range(1, 7))) + ["all"]}
        out["gen_outcomes_both_correct"] = {
            j: {o: sum(r["swap"]["per_thought"][j]["gen_both_correct"][o] for r in tr)
                for o in ("donor", "base", "other")} for j in map(str, range(1, 7))}
        out["readout_mean"] = {
            j: {key: statistics.mean(r["readout"][j][key] for r in tr) if tr else None
                for key in ("frontier", "even_frontier", "reached", "even_reached", "path", "even_path")}
            for j in map(str, range(1, 7))}
        out["identity_patch_all_ok"] = all(r.get("identity_patch_ok") for r in runs)
    out["valid_curves"] = {s: recs[arm][s]["train"]["valid"] for s in SEEDS if s in recs[arm]}
    out["resumes"] = {s: recs[arm][s]["train"]["resumed_at_epoch"] for s in SEEDS
                      if s in recs[arm] and recs[arm][s]["train"]["resumed_at_epoch"]}
    out["events"] = {s: recs[arm][s]["train"]["events"] for s in SEEDS
                     if s in recs[arm] and recs[arm][s]["train"]["events"]}
    return out


def analyze(root):
    recs = load(root)
    res = {"n_records": {a: len(v) for a, v in recs.items()}}
    res["sanity_identity_patch"] = all(r.get("identity_patch_ok") for a in ARMS if thought_arm(a)
                                       for r in recs[a].values())
    res["S11"] = s11(recs)
    res["N11_P"], res["N11_S"] = n11(recs, "P"), n11(recs, "S")
    need_p = res["N11_P"]["outcome"]
    res["H11a"] = h11a(recs, need_p)
    res["H11b"] = h11b(recs, need_p)
    res["H11c"] = h11c(recs)
    d = {"arms": {a: describe_arm(recs, a) for a in ARMS}}
    sc = paired(recs, "SC", "SN")
    sc["p_SC_more"] = mcnemar_one_sided(sc["only_SC"], sc["only_SN"])
    sc["p_SN_more"] = mcnemar_one_sided(sc["only_SN"], sc["only_SC"])
    d["SC_vs_SN"] = sc
    pn = paired(recs, "PN", "SN")
    pn["p_two_sided"] = mcnemar_two_sided(pn["only_PN"], pn["only_SN"])
    d["PN_vs_SN"] = pn
    res["descriptive"] = d
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r11"))
    a = ap.parse_args()
    res = analyze(a.root)
    with open(os.path.join(a.root, "analysis_r11.json"), "w") as f:
        json.dump(res, f, indent=1)
    if not res["sanity_identity_patch"]:
        print("SANITY FAILURE: identity patch not bitwise equal in some run; the round stops (prereg).")
    for key in ("S11", "N11_P", "N11_S", "H11a", "H11b", "H11c"):
        print(key, res[key]["outcome"])


if __name__ == "__main__":
    main()
