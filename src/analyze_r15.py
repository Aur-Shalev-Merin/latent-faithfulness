"""Analysis of round 15 (PREREG_R15.md): implements its decision rules and writes results_r15/analysis_r15.json. It refuses to
run until all 12 runs are finished. Usage: python src/analyze_r15.py [--root results_r15] [--root14 results_r14]"""
import argparse
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14 as R  # noqa: E402
from analyze_r11 import mcnemar_one_sided, wilson  # noqa: E402
from analyze_r12 import EPS, MIN_SEEDS, converged, read, status  # noqa: E402
from r15 import SEEDS, record_path  # noqa: E402

CHANGE = 0.10                                       # a model falls or rises if its mean swap score moves by more than this
EARLY, LATE, END = (5, 10, 15), (70, 75, 80), (86, 88, 90)


def load(root):
    out = {s: read(record_path(root, s)) for s in SEEDS}
    return {s: r for s, r in out.items() if r is not None}


def sanity(recs):
    """Nothing about use: how many runs are finished, and the two checks that can stop the round."""
    return {"finished": len(recs), "missing": [s for s in SEEDS if s not in recs], "start_check_ok": all(r["train"]["start_check"]["ok"] for r in recs.values()),
            "identity_ok": all(r["identity_patch_ok"] for r in recs.values())}


def usable(recs):
    return [s for s in SEEDS if s in recs and converged(recs[s])]


def h15a(recs):
    """Does use last? The share of the models that still use a thought at the end."""
    x = [status(recs[s]) for s in usable(recs)]
    n, u = len(x), x.count("use")
    return {"n": n, "use": u, "middle": x.count("middle"), "bypass": x.count("bypass"), "wilson": wilson(u, n),
            "outcome": "not evaluable" if n < MIN_SEEDS else "supported" if u >= 0.7 * n - EPS else "falsified" if u <= 0.3 * n + EPS else "partial"}


def window(r, epochs):
    p = {x["epoch"]: x["swap"]["isr_any"] for x in r["train"]["probes"]}
    return st.mean(p[e] for e in epochs)


def change(recs, a, b):
    """H15b and H15c: does the swap score fall from window a to window b in more models than it rises in?"""
    d = {s: window(recs[s], b) - window(recs[s], a) for s in usable(recs)}
    n, falls, rises = len(d), sum(v < -CHANGE - EPS for v in d.values()), sum(v > CHANGE + EPS for v in d.values())
    p = mcnemar_one_sided(falls, rises)
    return {"n": n, "falls": falls, "rises": rises, "p": p, "mean_change": st.mean(d.values()) if d else None, "change": d,
            "outcome": "not evaluable" if n < MIN_SEEDS else "supported" if p < 0.05 else "falsified" if falls <= 1 else "unclear"}


def describe(r, r14):
    t = r["train"]
    return {"status": status(r), "converged": converged(r), "acc": r["acc_gen"], "isr": r["swap"]["isr"], "removed": r["removed"],
            "ablations": r["ablations"], "node_swap": r["node_swap"], "longer": r["longer"], "resumes": t["resumed_at_epoch"],
            "by_epoch": [(p["epoch"], p["swap"]["isr_any"], p["acc"], p["without_thoughts"]) for p in t["probes"]],
            "loss_by_epoch": [round(st.mean(x), 5) for x in t["losses"]],
            "round14": {"status": status(r14), "acc": r14["acc_gen"], "isr": r14["swap"]["isr"], "removed": r14["removed"], "node_swap": r14["node_swap"]}}


def analyze(root, root14):
    recs = load(root)
    old = {s: read(R.record_path(root14, "F", s)) for s in recs}
    return {"sanity": sanity(recs), "H15a": h15a(recs), "H15b": change(recs, EARLY, LATE), "H15c": change(recs, LATE, END),
            "round14_users": sum(status(r) == "use" for r in old.values()), "runs": {s: describe(r, old[s]) for s, r in recs.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "results_r15"))
    ap.add_argument("--root14", default=os.path.join(os.path.dirname(HERE), "results_r14"))
    a = ap.parse_args()
    s = sanity(load(a.root))
    assert not s["missing"], f"the round is not finished: {s['finished']} of {len(SEEDS)} runs"
    if not (s["start_check_ok"] and s["identity_ok"]):
        print("SANITY FAILURE: the round stops (prereg)", s)
    res = analyze(a.root, a.root14)
    with open(os.path.join(a.root, "analysis_r15.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("H15a", res["H15a"])
    for h in ("H15b", "H15c"):
        print(h, {k: v for k, v in res[h].items() if k != "change"})


if __name__ == "__main__":
    main()
