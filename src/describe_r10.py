"""Post hoc descriptive tables for round 10 (written after the preregistered analysis had been run).

python src/describe_r10.py  ->  results_r10/descriptive_r10.json
No decision rule depends on anything here. It reads the same per-run records as src/analyze_r10.py and
adds:
  - every user of C, CD and C9: cell, seed, swap score of every thought, first stage with use, the readout
    of its most-used thought, attention from EOT to x, and the status of the same seed under the hop
    curriculum (R4) and without a curriculum (R7 arm I or R9 arm N);
  - the swap scores of runs in the middle band;
  - use by shape (as many layers as hops, or more), for Coconut's curriculum (C and C9), exploratory;
  - accuracy at k*, at the end of the curriculum and at the end, by arm;
  - mean-ablation drop of the most-used thought, by status (consistency of the swap test with ablation);
  - stage-end swap scores of eventual users and bypassers, by stage;
  - compute (wall-clock seconds summed over runs).
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from analyze_r5 import isr_any, j_star, load_runs, r4_runs  # noqa: E402
from analyze_r7 import st, eot_attn_to_x  # noqa: E402
from analyze_r10 import first_use_stage  # noqa: E402
import grid_r7 as G7  # noqa: E402
import grid_r9 as G9  # noqa: E402
import grid_r10 as G  # noqa: E402


def rng(v):
    v = list(v)
    return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)} if v else {"n": 0}


def describe(root, r4dir, r7dir, r9dir):
    arms = {a: load_runs(os.path.join(root, a, "runs")) for a in ("C", "CD", "C9", "ID")}
    R4 = r4_runs(r4dir)
    I7 = load_runs(os.path.join(r7dir, "I", "runs"))
    N9 = load_runs(os.path.join(r9dir, "N", "runs"))
    out = {}

    def none_run(L, k, s):
        return I7.get(G7.i_name(L, k, s)) or N9.get(G9.n_name(L, k, s))

    users = []
    for a in ("C", "CD", "C9"):
        for r in arms[a].values():
            if st(r) != "use":
                continue
            c = r["config"]
            L, k, s = c["L"], c["kstar"], c["seed"]
            j = j_star(r["isr"])
            users.append({"arm": a, "cell": f"L{L}k{k}", "seed": s,
                          "isr": {t: round(v, 3) for t, v in r["isr"].items()},
                          "first_use_stage": first_use_stage(r["curriculum_log"]),
                          "jstar": j, "m_hat": r["isr_cross"][str(j)]["m_hat"],
                          "eot_attn_to_x": round(eot_attn_to_x(r), 3),
                          "R4": st(R4.get((L, k, "latent", s))), "no_curriculum": st(none_run(L, k, s))})
    out["users"] = sorted(users, key=lambda u: (u["arm"], u["cell"], u["seed"]))
    out["users_by_arm_and_jstar"] = {a: dict(Counter(f"j{u['jstar']}_m{u['m_hat']}" for u in users if u["arm"] == a))
                                     for a in ("C", "CD", "C9")}
    out["CD_users"] = [u for u in users if u["arm"] == "CD"]

    out["middle_swap_scores"] = {a: sorted(round(isr_any(r["isr"]), 3) for r in arms[a].values() if st(r) == "middle")
                                 for a in arms}

    shape = {"L=k": Counter(), "L>k": Counter()}
    for a in ("C", "C9"):
        for r in arms[a].values():
            c = r["config"]
            shape["L=k" if c["L"] == c["kstar"] else "L>k"][st(r)] += 1
    out["coconut_use_by_shape_exploratory"] = {k: dict(v) | {"n": sum(v.values())} for k, v in shape.items()}

    out["accuracy_at_kstar"] = {a: rng(r["acc_at_kstar"] for r in arms[a].values()) for a in arms}
    out["end_of_curriculum_accuracy"] = {a: rng(r["snapshot"]["acc_at_kstar"] for r in arms[a].values()) for a in arms}

    abl = {}
    for a in arms:
        for lab in ("use", "bypass", "middle"):
            v = [r["ablation_mean_drop"][str(j_star(r["isr"]))] for r in arms[a].values() if st(r) == lab]
            if v:
                abl[f"{a}_{lab}"] = rng(round(x, 4) for x in v)
    out["mean_ablation_drop_of_most_used_thought"] = abl

    traj = {}
    for a in ("C", "CD", "C9"):
        for lab in ("use", "bypass"):
            per = {}
            for r in arms[a].values():
                if st(r) != lab:
                    continue
                for e in r["curriculum_log"]:
                    if "isr" in e:
                        per.setdefault(str(e["coconut_stage"]), []).append(max(v["isr"] for v in e["isr"].values()))
            traj[f"{a}_{lab}"] = {s: rng(round(x, 3) for x in v) for s, v in sorted(per.items())}
    out["stage_end_max_swap_score_by_final_status"] = traj

    out["compute"] = {a: {"runs": len(arms[a]), "cpu_hours": round(sum(r["wallclock_s"] for r in arms[a].values()) / 3600, 2)}
                      for a in arms}
    out["compute"]["total_cpu_hours"] = round(sum(v["cpu_hours"] for v in out["compute"].values()), 2)
    return out


def main():
    root = os.path.join(ROOT, "results_r10")
    res = describe(root, os.path.join(ROOT, "results_r4"), os.path.join(ROOT, "results_r7"), os.path.join(ROOT, "results_r9"))
    with open(os.path.join(root, "descriptive_r10.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
