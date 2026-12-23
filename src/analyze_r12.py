"""Analysis of round 12 (PREREG_R12.md): implements its gates and decision rules and writes
results_r12/analysis_r12.json. Usage: python src/analyze_r12.py [--root results_r12]"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_r11 import binom_tail, mcnemar_one_sided, wilson  # noqa: E402
from r12 import ARMS, PILOT_SEED, SEEDS  # noqa: E402

USE, BYPASS, CONVERGED, MIN_PAIRS, MIN_SEEDS, MIN_USERS, STEP = 0.7, 0.3, 0.90, 100, 8, 5, 0.5
EPS = 1e-9


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load(root):
    out = {a: {s: read(os.path.join(root, a, f"{a}_s{s}.json")) for s in SEEDS} for a in ARMS}
    return {a: {s: r for s, r in v.items() if r is not None} for a, v in out.items()}


def phase1_end(rec):
    return next(p for p in rec["train"]["probes"] if p["epoch"] == rec["sizes"]["phase1"])


def pilot_gate(root, level):
    """Accuracy and the identity check only. The level is usable if F and O converge and F also reaches
    0.90 with the name hidden at the end of phase 1. D is run in the grid only if its pilot converges."""
    r = {a: read(os.path.join(root, "pilot", level, a, f"{a}_s{PILOT_SEED[level]}.json")) for a in ARMS}
    out = {"level": level, "complete": all(r.values()), "acc": {a: x and x["acc_gen"] for a, x in r.items()},
           "F_hidden_phase1_acc": r["F"] and phase1_end(r["F"])["acc_gen"],
           "D_phase1_acc": r["D"] and phase1_end(r["D"])["acc_gen"]}
    out["identity_ok"] = out["complete"] and all(x["identity_patch_ok"] for x in r.values())
    ok = {a: x is not None and x["acc_gen"] >= CONVERGED for a, x in r.items()}
    out["passed"] = bool(out["identity_ok"] and ok["F"] and ok["O"] and out["F_hidden_phase1_acc"] >= CONVERGED)
    out["run_D"] = bool(out["passed"] and ok["D"])
    return out


def choose_level(root):
    """(level or None, gates): A if its pilots pass; B only after a complete, failed A."""
    a = pilot_gate(root, "A")
    if a["passed"]:
        return "A", {"A": a}
    b = pilot_gate(root, "B")
    return ("B" if a["complete"] and a["identity_ok"] and b["passed"] else None), {"A": a, "B": b}


def converged(r):
    return r is not None and r["acc_gen"] >= CONVERGED and r["swap"]["n_both_correct"] >= MIN_PAIRS


def status(r):
    x = r["swap"]["isr_any"]
    return "use" if x > USE else "bypass" if x < BYPASS else "middle"


def paired(recs, x, y):
    seeds = [s for s in SEEDS if converged(recs[x].get(s)) and converged(recs[y].get(s))]
    u = {a: [status(recs[a][s]) == "use" for s in seeds] for a in (x, y)}
    n, b = len(seeds), sum(p and not q for p, q in zip(u[x], u[y]))
    c = sum(q and not p for p, q in zip(u[x], u[y]))
    return {"n": n, "seeds": seeds, f"users_{x}": sum(u[x]), f"users_{y}": sum(u[y]), f"only_{x}": b, f"only_{y}": c,
            f"wilson_{x}": wilson(sum(u[x]), n), f"wilson_{y}": wilson(sum(u[y]), n), "p": mcnemar_one_sided(b, c)}


def h12a(recs):
    o = paired(recs, "F", "O")
    n, f, c = o["n"], o["users_F"], o["users_O"]
    o["outcome"] = ("not evaluable" if n < MIN_SEEDS else "falsified" if f <= 0.3 * n + EPS else
                    "supported" if f >= 0.7 * n - EPS and o["p"] < 0.05 else
                    "use without forcing" if f >= 0.7 * n - EPS and c >= 0.7 * n - EPS else "partial")
    return o


def h12b(recs):
    if not recs["D"]:
        return {"outcome": "not run (D pilot did not converge)"}
    o = paired(recs, "F", "D")
    n = o["n"]
    o["d"] = (o["users_F"] - o["users_D"]) / n if n else None
    o["outcome"] = ("not evaluable" if n < MIN_SEEDS else "supported" if o["d"] >= 0.5 - EPS and o["p"] < 0.05 else
                    "falsified" if o["d"] < 0.15 - EPS else "partial")
    return o


def counts(recs, arm):
    st = [status(r) for r in recs[arm].values() if converged(r)]
    return {"n_finished": len(recs[arm]), "n_converged": len(st), **{k: st.count(k) for k in ("use", "middle", "bypass")}}


def h12c(recs):
    c = counts(recs, "O")
    n = c["n_converged"]
    c.update(wilson_bypass=wilson(c["bypass"], n), p_bypass_majority=binom_tail(c["bypass"], n))
    c["outcome"] = ("not evaluable" if n < MIN_SEEDS else "falsified" if c["use"] > 0.3 * n + EPS else
                    "supported" if c["bypass"] >= 0.7 * n - EPS and c["use"] <= 0.2 * n + EPS else "partial")
    return c


def h12d(recs):
    x = {s: r["node_swap"]["score"] for s, r in recs["F"].items() if converged(r) and status(r) == "use"}
    scored = [v for v in x.values() if v is not None]
    n, k = len(scored), sum(v > STEP for v in scored)
    return {"n_users": len(x), "n_scored": n, "scores": x, "n_steps": k, "wilson": wilson(k, n),
            "outcome": "not evaluable" if n < MIN_USERS else "supported" if k >= 0.7 * n - EPS else
            "falsified" if k <= 0.3 * n + EPS else "partial"}


def describe(recs, arm):
    rs = recs[arm]
    if not rs:
        return {"n_finished": 0}
    return {**counts(recs, arm), "mean_acc": statistics.mean(r["acc_gen"] for r in rs.values()),
            "runs": {s: {"acc": r["acc_gen"], "both_twins_right": r["both_twins_right"], "status": status(r),
                         "converged": converged(r), "isr": r["swap"]["isr"], "removed": r["removed"],
                         "ablations": r["ablations"], "node_swap": r["node_swap"], "longer": r["longer"],
                         "phase1_end": phase1_end(r),
                         "phase2_isr_any": [(p["epoch"], p["swap"]["isr_any"], p["acc_gen"])
                                            for p in r["train"]["probes"] if "swap" in p],
                         "resumes": r["train"]["resumed_at_epoch"], "events": r["train"]["events"]}
                     for s, r in rs.items()}}


def analyze(root):
    recs, (level, gates) = load(root), choose_level(root)
    return {"level": level, "gates": gates, "n_records": {a: len(v) for a, v in recs.items()},
            "one_level": {r["level"] for v in recs.values() for r in v.values()} <= {level},
            "identity_patch_ok": all(r["identity_patch_ok"] for v in recs.values() for r in v.values()),
            "H12a": h12a(recs), "H12b": h12b(recs), "H12c": h12c(recs), "H12d": h12d(recs),
            "arms": {a: describe(recs, a) for a in ARMS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "results_r12"))
    a = ap.parse_args()
    res = analyze(a.root)
    with open(os.path.join(a.root, "analysis_r12.json"), "w") as f:
        json.dump(res, f, indent=1)
    if not res["identity_patch_ok"]:
        print("SANITY FAILURE: identity patch; the round stops (prereg)")
    print("level", res["level"], res["n_records"])
    for h in ("H12a", "H12b", "H12c", "H12d"):
        print(h, res[h]["outcome"])


if __name__ == "__main__":
    main()
