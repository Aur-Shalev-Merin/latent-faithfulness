"""Descriptive and post hoc tables of round 14, written after src/analyze_r14.py had been run once.
Reads the stored records only and writes results_r14/descriptive_r14.json. Usage: python src/describe_r14.py"""
import glob
import json
import os
import re
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_r14")


def load(arm):
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, arm, "*.json"))):
        out[int(re.search(r"s(\d+)\.json", p).group(1))] = json.load(open(p))
    return out


def summary(x):
    return {"median": st.median(x), "mean": st.mean(x), "min": min(x), "max": max(x)}


def main():
    F, O = load("F"), load("O")
    seeds = sorted(O)
    rows = {}
    for s in seeds:
        f, o = F[s], O[s]
        pf = [(p["phase2_epoch"], p["swap"]["isr_any"], p["acc"]) for p in f["train"]["probes"]]
        late = [i for e, i, _ in pf if e >= 16]
        early = [i for e, i, _ in pf if 2 <= e <= 10]
        rows[s] = {"acc_F": f["acc_gen"], "acc_O": o["acc_gen"], "isr_F": f["swap"]["isr_any"], "isr_O": o["swap"]["isr_any"],
                   "j_star_F": f["swap"]["j_star"], "isr_early_F": st.mean(early), "isr_late_F": st.mean(late),
                   "n_used_thoughts_F": sum(v > 0.7 for v in f["swap"]["isr"].values()),
                   "removed_gen_F": f["removed"]["gen"], "removed_choice_F": f["removed"]["choice"],
                   "removed_gen_O": o["removed"]["gen"], "removed_choice_O": o["removed"]["choice"],
                   "mean_all_F": f["ablations"]["all"], "mean_all_O": o["ablations"]["all"],
                   "node_score_F": f["node_swap"]["score"], "node_best_F": f["node_swap"]["best"],
                   "node_control_F": max(f["node_swap"]["by_node"]["control"]["rate"].values()),
                   "node_score_O": o["node_swap"]["score"], "longer_F": f["longer"], "longer_O": o["longer"],
                   "phase1_epochs": sum(x[2] == 1 for x in f["train"]["schedule"])}
    R = rows.values()
    probes_o = [p["swap"]["isr_any"] for r in O.values() for p in r["train"]["probes"]]
    out = {
        "runs": {"F": len(F), "O": len(O), "F_learned": sum(r["outcome"] == "learned" for r in F.values()),
                 "stuck": {s: (r["outcome"], len(r["train"]["schedule"])) for s, r in F.items() if r["outcome"] != "learned"}},
        "users_of_all_16_F": sum(r["isr_F"] > 0.7 for r in R),
        "acc": {"F": summary([r["acc_F"] for r in R]), "O": summary([r["acc_O"] for r in R]),
                "O_minus_F": summary([r["acc_O"] - r["acc_F"] for r in R]), "pairs_with_O_higher": sum(r["acc_O"] > r["acc_F"] for r in R)},
        "isr": {"F": summary([r["isr_F"] for r in R]), "O_max_final": max(r["isr_O"] for r in R), "O_max_any_probe": max(probes_o)},
        "removed_choice": {"F": summary([r["removed_choice_F"] for r in R]), "O": summary([r["removed_choice_O"] for r in R])},
        "removed_gen": {"F": summary([r["removed_gen_F"] for r in R]), "O": summary([r["removed_gen_O"] for r in R])},
        "mean_replaced": {"F": summary([r["mean_all_F"] for r in R]), "O": summary([r["mean_all_O"] for r in R])},
        "fade": {s: (round(r["isr_early_F"], 3), round(r["isr_late_F"], 3)) for s, r in rows.items()},
        "isr_F_constant_rate_then_decay": {s: [round(st.mean([p["swap"]["isr_any"] for p in F[s]["train"]["probes"] if lo <= p["phase2_epoch"] <= hi]), 3)
                                               for lo, hi in ((2, 10), (12, 20))] for s in seeds},
        "first_thought_is_most_used": sum(r["j_star_F"] == 1 for r in R),
        "longer": {h: {a: summary([r[f"longer_{a}"][h] for r in R]) for a in "FO"} for h in ("6", "7")},
        "phase1_epochs": summary([r["phase1_epochs"] for r in R]), "by_seed": rows}
    with open(os.path.join(ROOT, "descriptive_r14.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "by_seed"}, indent=1))
    for s, r in rows.items():
        print(s, "node", r["node_best_F"], round(r["node_score_F"], 3), "control", round(r["node_control_F"], 4), "| thoughts used", r["n_used_thoughts_F"])


if __name__ == "__main__":
    main()
