"""Analysis of round 11 (PREREG_R11.md): GPT-2 with Coconut on ProsQA. Implements the preregistered
rules and writes results_r11/analysis_r11.json.

Definitions (per run, from its record; every measure on the 800 held-out problems):
  acc_gen     greedy exact-match accuracy (Coconut's metric), final model
  converged   acc_gen >= 0.90
  trained     forced-choice accuracy >= 0.60, and for thought models at least 100 swap pairs whose
              clean runs are both right
  ISR_j       share of those pairs whose patched base run prefers the donor's option, thought j
  ISR_any     max over j = 1..6; j* the argmax
  status      use if ISR_any > 0.7, bypass if < 0.3, otherwise middle; a middle run is
              'middle, erase-sensitive' if replacing thought j* by its mean lowers forced-choice
              accuracy by at least 0.10, and 'middle, unclear' otherwise
  need        b = mean acc_gen of a start's no-thought runs: solved if b >= 0.99875 (at most one error
              in 800 on average), nearly solved if 0.99 <= b < 0.99875, unsolved if b < 0.99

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
from r11_coconut import ARMS, KEYS, SEEDS  # noqa: E402

USE, BYPASS = 0.7, 0.3
TRAINED_ACC, MIN_PAIRS, CONVERGED = 0.60, 100, 0.90
ERASE_SENSITIVE = 0.10
SOLVED, NEARLY = 0.99875, 0.99
MIN_SEEDS = 8
P_ARMS, S_ARMS = ["PB", "PC", "PN", "PW"], ["SB", "SC", "SN"]
WAVE1 = {"P": ["PB", "PC"], "S": ["SB"]}
WAVE2 = {"P": ["PW", "PN"], "S": ["SC", "SN"]}
DRY = {"PC": [992], "PB": [992], "SC": [993, 994]}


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
    """Exact one-sided test that the first condition has more: b seeds only in the first, c only in
    the second."""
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


def converged(rec):
    return rec is not None and rec["acc_gen"] >= CONVERGED


def status(rec):
    x = rec["swap"]["isr_any"]
    return "use" if x > USE else "bypass" if x < BYPASS else "middle"


def detailed_status(rec):
    s = status(rec)
    if s != "middle":
        return s
    drop = rec["acc_choice"] - rec["ablations"][str(rec["swap"]["j_star"])]
    return "middle, erase-sensitive" if drop >= ERASE_SENSITIVE - 1e-9 else "middle, unclear"  # accuracies are k/800


def counts(recs, arm):
    tr = [recs[arm][s] for s in SEEDS if trained(recs[arm].get(s))]
    st = [status(r) for r in tr]
    return {"n": len(tr), "use": st.count("use"), "middle": st.count("middle"), "bypass": st.count("bypass")}


def paired(recs, x, y, what="use"):
    """Seeds at which both arms' runs are trained; per seed, whether each has status `what`."""
    seeds = [s for s in SEEDS if trained(recs[x].get(s)) and trained(recs[y].get(s))]
    ux = [status(recs[x][s]) == what for s in seeds]
    uy = [status(recs[y][s]) == what for s in seeds]
    return {"seeds": seeds, "n": len(seeds), f"{what}_{x}": sum(ux), f"{what}_{y}": sum(uy),
            f"only_{x}": sum(a and not b for a, b in zip(ux, uy)),
            f"only_{y}": sum(b and not a for a, b in zip(ux, uy))}


def median(xs):
    return statistics.median(xs) if xs else None


def s_arms_run(recs):
    return any(recs[a] for a in S_ARMS)


# ------------------------------------------------------------------------------- gates and checks

def dry_gate(root):
    """Before the grid: the PC and PB dry runs (seed 992) must finish with the identity check passing
    and PC at acc_gen >= 0.90; the random-start arms run only if at least one of the two SC dry runs
    (seeds 993, 994) converges."""
    out = {}
    for arm, seeds in DRY.items():
        for s in seeds:
            p = os.path.join(root, "dry", arm, f"{arm}_s{s}.json")
            out[f"{arm}_s{s}"] = json.load(open(p)) if os.path.exists(p) else None
    pc = out["PC_s992"]
    sc = [out["SC_s993"], out["SC_s994"]]
    res = {"PC_s992_acc_gen": pc and pc["acc_gen"], "PB_s992_acc_gen": out["PB_s992"] and out["PB_s992"]["acc_gen"],
           "SC_pilot_acc_gen": [r and r["acc_gen"] for r in sc],
           "identity_ok": bool(pc and pc.get("identity_patch_ok"))}
    res["complete"] = all(v is not None for v in out.values())
    res["grid_allowed"] = res["complete"] and res["identity_ok"] and pc["acc_gen"] >= CONVERGED
    res["s_arms"] = res["complete"] and any(r["acc_gen"] >= CONVERGED for r in sc)
    return res


def s11(recs):
    """Replication of Coconut's accuracy after its 50 epochs, and the gate before wave 2."""
    done = [recs["PC"][s] for s in SEEDS if s in recs["PC"]]
    acc = [r["train"]["at_coconut_end"]["acc_gen"] for r in done]
    n_hit = sum(a >= CONVERGED for a in acc)
    out = {"n_finished": len(done), "n_acc_ge_0.90": n_hit, "acc_gen_epoch50": acc}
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


def e11(recs):
    """Rizvi-Martel et al.'s erase result inside PC, after Coconut's 50 epochs (their setting): the
    drop in forced-choice accuracy when every latent token is removed (markers kept: Coconut's input
    with its latent tokens deleted; the question-only version is reported alongside)."""
    done = [recs["PC"][s] for s in SEEDS if s in recs["PC"]]
    at = [r["train"]["at_coconut_end"] for r in done]
    drop = [a["acc_choice"] - a["erase_all"]["choice_markers_only"] for a in at]
    drop_q = [a["acc_choice"] - a["erase_all"]["choice_question_only"] for a in at]
    out = {"n": len(done), "acc_choice": [a["acc_choice"] for a in at], "drop_markers_only": drop,
           "drop_question_only": drop_q, "median_drop": median(drop), "median_drop_question_only": median(drop_q),
           "erase_all": [a["erase_all"] for a in at]}
    if len(done) < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif out["median_drop"] <= 0.02 + 1e-9:
        out["outcome"] = "replicated"
    elif out["median_drop"] >= 0.10 - 1e-9:
        out["outcome"] = "not replicated"
    else:
        out["outcome"] = "partial"
    return out


def n11(recs, start):
    """Need for one start: the mean held-out accuracy of its fully trained no-thought runs."""
    arm = "PB" if start == "P" else "SB"
    runs = [recs[arm][s] for s in SEEDS if s in recs[arm]]
    out = {"arm": arm, "n": len(runs)}
    if len(runs) < MIN_SEEDS:
        out["outcome"] = "not evaluable"
        return out
    b = statistics.mean(r["acc_gen"] for r in runs)
    out["b"] = b
    out["b_epoch50"] = statistics.mean(r["train"]["at_coconut_end"]["acc_gen"] for r in runs)
    out["acc_gen"] = [r["acc_gen"] for r in runs]
    eps = 1e-9  # b is a mean of multiples of 1/800
    out["outcome"] = "solved" if b >= SOLVED - eps else "nearly solved" if b >= NEARLY - eps else "unsolved"
    return out


# ------------------------------------------------------------------------------------ hypotheses

def h11a(recs):
    """Primary: PC bypasses its thoughts."""
    c = counts(recs, "PC")
    n = c["n"]
    out = dict(c, wilson_bypass=wilson(c["bypass"], n), wilson_use=wilson(c["use"], n),
               p_bypass_majority=binom_tail(c["bypass"], n), prediction="supported")
    if n < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif c["use"] > 0.3 * n:
        out["outcome"] = "falsified"
    elif c["bypass"] >= 0.7 * n and c["use"] <= 0.2 * n:
        out["outcome"] = "supported"
    else:
        out["outcome"] = "partial"
    return out


def h11b(recs, arm, need):
    """Without a curriculum, use follows need (rounds 7-9): bypass where the start's no-thought runs
    solve ProsQA, use where they leave it unsolved."""
    c = counts(recs, arm)
    n = c["n"]
    out = dict(c, need=need, wilson_use=wilson(c["use"], n), wilson_bypass=wilson(c["bypass"], n))
    if n < MIN_SEEDS or need == "not evaluable":
        out["prediction"], out["outcome"] = None, "not evaluable"
    elif need == "solved":
        out["prediction"] = "bypass"
        out["p_bypass_majority"] = binom_tail(c["bypass"], n)
        out["outcome"] = ("falsified" if c["use"] > 0.2 * n else
                          "supported" if c["bypass"] >= 0.9 * n else "partial")
    elif need == "unsolved":
        out["prediction"] = "use"
        out["p_use_majority"] = binom_tail(c["use"], n)
        out["outcome"] = ("supported" if c["use"] >= 0.9 * n else
                          "falsified" if c["use"] < 0.7 * n else "partial")
    else:
        out["prediction"], out["outcome"] = None, "no prediction (nearly solved)"
    return out


def h11c(recs, need_p):
    """Does Coconut's curriculum change use in pretrained GPT-2? PC against PN, same seeds."""
    p = paired(recs, "PC", "PN")
    out = dict(p)
    n = p["n"]
    out["p_PC_more"] = mcnemar_one_sided(p["only_PC"], p["only_PN"])
    out["p_PN_more"] = mcnemar_one_sided(p["only_PN"], p["only_PC"])
    if n < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif p["use_PC"] >= 0.6 * n and out["p_PC_more"] < 0.05:
        out["outcome"] = "creates use"
    elif p["use_PN"] >= 0.6 * n and out["p_PN_more"] < 0.05:
        out["outcome"] = "reduces use"
    elif abs(p["use_PC"] - p["use_PN"]) <= 1:
        out["outcome"] = "no difference"
    else:
        out["outcome"] = "partial"
    # H11a predicts PC bypasses; H11b predicts PN bypasses if need is solved and uses if unsolved
    out["prediction"] = {"solved": "no difference", "unsolved": "reduces use"}.get(need_p)
    return out


def h11d(recs):
    """A start that already answers without thoughts persists: PW bypasses at least as often as PC."""
    p = paired(recs, "PC", "PW", what="bypass")
    out = dict(p)
    n = p["n"]
    out["p_PC_bypasses_more"] = mcnemar_one_sided(p["only_PC"], p["only_PW"])
    out["ceiling"] = n > 0 and p["bypass_PC"] >= 0.9 * n
    if n < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif out["p_PC_bypasses_more"] < 0.05:
        out["outcome"] = "falsified"
    elif p["bypass_PW"] >= p["bypass_PC"] - 1:
        out["outcome"] = "supported"
    else:
        out["outcome"] = "partial"
    out["prediction"] = "supported"
    return out


def h11e(recs):
    """Does pretraining change use under the curriculum? PC against SC, two-sided; only if at least 8
    SC runs converged."""
    n_conv = sum(converged(recs["SC"].get(s)) for s in SEEDS)
    p = paired(recs, "PC", "SC")
    out = dict(p, n_SC_converged=n_conv)
    out["p_two_sided"] = mcnemar_two_sided(p["only_PC"], p["only_SC"])
    if not recs["SC"]:
        out["outcome"] = "not run (SC pilot did not converge)"
    elif n_conv < MIN_SEEDS or p["n"] < MIN_SEEDS:
        out["outcome"] = "not evaluable"
    elif out["p_two_sided"] < 0.05:
        out["outcome"] = "pretraining reduces use" if p["only_SC"] > p["only_PC"] else "pretraining increases use"
    else:
        out["outcome"] = "no detectable difference"
    out["prediction"] = None
    return out


# ---------------------------------------------------------------------------------- description

def describe_arm(recs, arm):
    runs = [recs[arm][s] for s in SEEDS if s in recs[arm]]
    out = {"n_finished": len(runs), "n_trained": sum(trained(r) for r in runs),
           "n_converged": sum(converged(r) for r in runs),
           "acc_gen": [r["acc_gen"] for r in runs], "acc_choice": [r["acc_choice"] for r in runs],
           "acc_choice_partners": [r["acc_choice_partners"] for r in runs],
           "acc_gen_epoch50": [r["train"]["at_coconut_end"]["acc_gen"] for r in runs]}
    if thought_arm(arm) and runs:
        tr = [r for r in runs if trained(r)]
        out["status"] = {r["seed"]: detailed_status(r) for r in tr}
        out["isr_any"] = {r["seed"]: r["swap"]["isr_any"] for r in runs}
        out["j_star"] = {r["seed"]: r["swap"]["j_star"] for r in runs}
        out["erase_all_final"] = {r["seed"]: r["erase_all"] for r in runs}
        mean = lambda xs: statistics.mean(xs) if xs else None  # noqa: E731
        out["mean_isr_by_thought"] = {j: mean([r["swap"]["per_thought"][j]["isr"] for r in tr])
                                      for j in map(str, range(1, 7))}
        out["mean_ablation_by_thought"] = {j: mean([r["ablations"][j] for r in tr])
                                           for j in list(map(str, range(1, 7))) + ["all"]}
        out["gen_outcomes_both_correct"] = {
            j: {o: sum(r["swap"]["per_thought"][j]["gen_both_correct"][o] for r in tr)
                for o in ("donor", "base", "other")} for j in map(str, range(1, 7))}
        out["readout_mean"] = {j: {key: mean([r["readout"][j][key] for r in tr])
                                   for key in KEYS}
                               for j in map(str, range(1, 7))}
        out["identity_patch_all_ok"] = all(r.get("identity_patch_ok") for r in runs)
    out["valid_curves"] = {r["seed"]: r["train"]["valid"] for r in runs}
    out["resumes"] = {r["seed"]: r["train"]["resumed_at_epoch"] for r in runs if r["train"]["resumed_at_epoch"]}
    out["events"] = {r["seed"]: r["train"]["events"] for r in runs if r["train"]["events"]}
    return out


def analyze(root):
    recs = load(root)
    res = {"n_records": {a: len(v) for a, v in recs.items()}, "s_arms_run": s_arms_run(recs)}
    res["sanity_identity_patch"] = all(r.get("identity_patch_ok") for a in ARMS if thought_arm(a)
                                       for r in recs[a].values())
    res["S11"] = s11(recs)
    res["E11"] = e11(recs)
    res["N11_P"], res["N11_S"] = n11(recs, "P"), n11(recs, "S")
    res["H11a"] = h11a(recs)
    res["H11b_PN"] = h11b(recs, "PN", res["N11_P"]["outcome"])
    res["H11b_SN"] = h11b(recs, "SN", res["N11_S"]["outcome"])
    res["H11c"] = h11c(recs, res["N11_P"]["outcome"])
    res["H11d"] = h11d(recs)
    res["H11e"] = h11e(recs)
    d = {"arms": {a: describe_arm(recs, a) for a in ARMS}}
    for x, y in (("SC", "SN"), ("PN", "SN"), ("PC", "PW")):
        q = paired(recs, x, y)
        q["p_two_sided"] = mcnemar_two_sided(q[f"only_{x}"], q[f"only_{y}"])
        d[f"{x}_vs_{y}_use"] = q
    res["descriptive"] = d
    return res


HYPOTHESES = ("S11", "E11", "N11_P", "N11_S", "H11a", "H11b_PN", "H11b_SN", "H11c", "H11d", "H11e")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results_r11"))
    a = ap.parse_args()
    res = analyze(a.root)
    with open(os.path.join(a.root, "analysis_r11.json"), "w") as f:
        json.dump(res, f, indent=1)
    if not res["sanity_identity_patch"]:
        print("SANITY FAILURE: identity patch not bitwise equal in some run; the round stops (prereg).")
    for key in HYPOTHESES:
        print(key, res[key]["outcome"])


if __name__ == "__main__":
    main()
