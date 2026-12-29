"""Analysis of round 14 (PREREG_R14.md): implements its gate and decision rules and writes
results_r14/analysis_r14.json. Usage: python src/analyze_r14.py [--root results_r14]"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_r11 import binom_tail, mcnemar_one_sided, wilson  # noqa: E402
from analyze_r12 import EPS, MIN_SEEDS, MIN_USERS, STEP, converged as _converged, read, status  # noqa: E402
from r14 import ARMS, SEEDS, record_path  # noqa: E402


def load(root):
    out = {a: {s: read(record_path(root, a, s)) for s in SEEDS} for a in ARMS}
    return {a: {s: r for s, r in v.items() if r is not None} for a, v in out.items()}


def gate(root):
    """Uses only whether F runs learned the task, and the identity check. O starts when all F runs are finished and at
    least 8 learned it."""
    f = load(root)["F"]
    ok = [s for s, r in f.items() if r["outcome"] == "learned"]
    out = {"finished": len(f), "learned": ok, "stuck": {s: r["outcome"] for s, r in f.items() if s not in ok},
           "identity_ok": all(f[s]["identity_patch_ok"] for s in ok)}
    out["passed"] = len(f) == len(SEEDS) and len(ok) >= MIN_SEEDS and out["identity_ok"]
    return out


def converged(r):
    return r is not None and r["outcome"] == "learned" and _converged(r)


def h14a(recs):
    seeds = [s for s in SEEDS if all(converged(recs[a].get(s)) for a in ARMS)]
    u = {a: [status(recs[a][s]) == "use" for s in seeds] for a in ARMS}
    n, f, o = len(seeds), sum(u["F"]), sum(u["O"])
    b, c = sum(x and not y for x, y in zip(u["F"], u["O"])), sum(y and not x for x, y in zip(u["F"], u["O"]))
    p = mcnemar_one_sided(b, c)
    return {"n": n, "seeds": seeds, "users_F": f, "users_O": o, "only_F": b, "only_O": c, "p": p, "wilson_F": wilson(f, n), "wilson_O": wilson(o, n),
            "outcome": "not evaluable" if n < MIN_SEEDS else "falsified" if f <= 0.3 * n + EPS else
            "supported" if f >= 0.7 * n - EPS and p < 0.05 else
            "use without forcing" if f >= 0.7 * n - EPS and o >= 0.7 * n - EPS else "partial"}


def counts(recs, arm):
    st = [status(r) for r in recs[arm].values() if converged(r)]
    return {"n_finished": len(recs[arm]), "n_converged": len(st), **{k: st.count(k) for k in ("use", "middle", "bypass")}}


def h14b(recs):
    c = counts(recs, "O")
    n = c["n_converged"]
    c.update(wilson_bypass=wilson(c["bypass"], n), p_bypass_majority=binom_tail(c["bypass"], n))
    c["outcome"] = ("not evaluable" if n < MIN_SEEDS else "falsified" if c["use"] > 0.3 * n + EPS else
                    "supported" if c["bypass"] >= 0.7 * n - EPS and c["use"] <= 0.2 * n + EPS else "partial")
    return c


def h14c(recs):
    x = {s: r["node_swap"]["score"] for s, r in recs["F"].items() if converged(r) and status(r) == "use"}
    scored = [v for v in x.values() if v is not None]
    n, k = len(scored), sum(v > STEP for v in scored)
    return {"n_users": len(x), "n_scored": n, "scores": x, "n_steps": k, "wilson": wilson(k, n),
            "outcome": "not evaluable" if n < MIN_USERS else "supported" if k >= 0.7 * n - EPS else
            "falsified" if k <= 0.3 * n + EPS else "partial"}


def describe(recs, arm):
    rs = {s: r for s, r in recs[arm].items() if r["outcome"] == "learned"}
    return {**counts(recs, arm), "mean_acc": statistics.mean(r["acc_gen"] for r in rs.values()) if rs else None,
            "runs": {s: {"acc": r["acc_gen"], "both_twins_right": r["both_twins_right"], "status": status(r), "converged": converged(r),
                         "isr": r["swap"]["isr"], "removed": r["removed"], "ablations": r["ablations"], "node_swap": r["node_swap"],
                         "longer": r["longer"], "phase1_epochs": sum(x[2] == 1 for x in r["train"]["schedule"]),
                         "end_of_phase1": r["train"]["probes"][0], "resumes": r["train"]["resumed_at_epoch"],
                         "isr_any_in_phase2": [(p["phase2_epoch"], p["swap"]["isr_any"], p["acc"]) for p in r["train"]["probes"]]}
                     for s, r in rs.items()}}


def analyze(root):
    recs, g = load(root), gate(root)
    h = {"H14a": h14a(recs), "H14b": h14b(recs), "H14c": h14c(recs)}
    if not g["passed"]:                                                     # no hypothesis is evaluated (Section 3)
        h = {k: dict(v, outcome="not evaluable") for k, v in h.items()}
    return {"gate": g, "n_records": {a: len(v) for a, v in recs.items()},
            "identity_patch_ok": all(r["identity_patch_ok"] for v in recs.values() for r in v.values() if r["outcome"] == "learned"),
            **h, "arms": {a: describe(recs, a) for a in ARMS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "results_r14"))
    a = ap.parse_args()
    g, recs = gate(a.root), load(a.root)
    assert g["finished"] == len(SEEDS) and (not g["passed"] or sorted(recs["O"]) == g["learned"]), "the round is not finished"
    res = analyze(a.root)
    with open(os.path.join(a.root, "analysis_r14.json"), "w") as f:
        json.dump(res, f, indent=1)
    if not res["identity_patch_ok"]:
        print("SANITY FAILURE: identity patch; the round stops (prereg)")
    print("gate", res["gate"], res["n_records"])
    for h in ("H14a", "H14b", "H14c"):
        print(h, res[h]["outcome"])


if __name__ == "__main__":
    main()
