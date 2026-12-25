"""Analysis of round 13 (PREREG_R13.md): Coconut's curriculum without thoughts (PZ) against round 11's PC and PB,
paired by seed. Writes results_r13/analysis_r13.json. Usage: python src/analyze_r13.py [--r13 DIR] [--r11 DIR]"""
import argparse
import json
import math
import os
import statistics
import sys
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r11_coconut import SEEDS  # noqa: E402

T975 = {7: 2.3646, 8: 2.3060, 9: 2.2622}      # two-sided 95% t quantiles for 8, 9 and 10 pairs
MIN_SEEDS = 8
CONFLICT = "twin, rule wrong, 3+ hops"
EPS = 1e-9


def paired(x, y):
    """Mean of x - y with a 95% t interval and the exact one-sided sign-flip p for a positive mean."""
    d = [a - b for a, b in zip(x, y)]
    n = len(d)
    out = {"n": n, "x": x, "y": y, "mean_x": statistics.mean(x) if n else None, "mean_y": statistics.mean(y) if n else None}
    if n < MIN_SEEDS:
        return dict(out, evaluable=False)
    m, h = statistics.mean(d), T975[n - 1] * statistics.stdev(d) / math.sqrt(n)
    total = sum(d)
    p = sum(sum(s * v for s, v in zip(signs, d)) >= total - EPS for signs in product((1, -1), repeat=n)) / 2 ** n
    return dict(out, evaluable=True, mean_diff=m, ci=[m - h, m + h], p_positive=p)


def rule(r, same, large, names):
    """names = (outcome if the interval's upper end is below `same`, outcome if the mean is at least `large`
    with p < 0.05)."""
    if not r["evaluable"]:
        return "not evaluable"
    if r["ci"][1] < same:
        return names[0]
    return names[1] if r["mean_diff"] >= large - EPS and r["p_positive"] < 0.05 else "partial"


def analyze(r13, r11):
    def read(p):
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)
    Z = {s: read(os.path.join(r13, "PZ", f"PZ_s{s}.json")) for s in SEEDS}
    Z = {s: r for s, r in Z.items() if r}
    old = {a: {s: read(os.path.join(r11, a, f"{a}_s{s}.json")) for s in SEEDS} for a in ("PC", "PB")}
    post = read(os.path.join(r11, "posthoc_r11.json"))["runs"]["PC"]
    seeds = sorted(Z)
    acc = lambda R_: [R_[s]["acc_gen"] for s in seeds]  # noqa: E731
    a = paired(acc(old["PC"]), acc(Z))
    a["outcome"] = rule(a, 0.02, 0.05, ("thoughts add nothing", "thoughts help"))
    b = paired(acc(Z), acc(old["PB"]))
    b["outcome"] = ("not evaluable" if not b["evaluable"] else "curriculum teaches the direct route"
                    if b["mean_diff"] >= 0.10 - EPS and b["p_positive"] < 0.05 else
                    "curriculum alone does not help" if b["mean_diff"] <= 0.02 + EPS else "partial")
    c = paired([post[str(s)]["acc"]["full"][CONFLICT] for s in seeds], [Z[s]["strata"]["acc"][CONFLICT] for s in seeds])
    c["outcome"] = rule(c, 0.10, 0.10, ("reads the name as well", "thoughts help it read the name"))
    return {"n_runs": len(Z), "H13a": a, "H13b": b, "H13c": c, "descriptive": {
        "after_50_epochs": {"PZ": [Z[s]["train"]["at_coconut_end"]["acc_gen"] for s in seeds],
                            "PC": [old["PC"][s]["train"]["at_coconut_end"]["acc_gen"] for s in seeds]},
        "twins": {"PZ": [Z[s]["acc_choice_partners"] for s in seeds], "PC": [old["PC"][s]["acc_choice_partners"] for s in seeds]},
        "strata": {"PZ": {s: Z[s]["strata"] for s in seeds},
                   "PC": {s: {k: post[str(s)][k]["full"] for k in ("acc", "same_option", "both_right")} for s in seeds}},
        "valid": {s: Z[s]["train"]["valid"] for s in seeds},
        "resumes_or_events": {s: [Z[s]["train"]["resumed_at_epoch"], Z[s]["train"]["events"]] for s in seeds
                              if Z[s]["train"]["resumed_at_epoch"] or Z[s]["train"]["events"]}}}


def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--r13", default=os.path.join(root, "results_r13"))
    ap.add_argument("--r11", default=os.path.join(root, "results_r11"))
    a = ap.parse_args()
    res = analyze(a.r13, a.r11)
    with open(os.path.join(a.r13, "analysis_r13.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("runs", res["n_runs"])
    for h in ("H13a", "H13b", "H13c"):
        print(h, res[h]["outcome"], {k: res[h].get(k) for k in ("mean_x", "mean_y", "mean_diff", "ci", "p_positive")})


if __name__ == "__main__":
    main()
