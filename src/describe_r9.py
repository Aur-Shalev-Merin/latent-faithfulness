"""Post hoc descriptive tables for round 9 (written after the preregistered analysis had been run).

python src/describe_r9.py  ->  results_r9/descriptive_r9.json
No decision rule depends on anything here. It reads the same per-run records as src/analyze_r9.py
(and its output, results_r9/analysis_r9.json) and adds:
  - NB (no thought, no curriculum) by cell: accuracy range, distance to the 0.999 boundary, runs that hit
    the 20,000-step cap, and how many of R4's no-thought models (same seeds, with the curriculum) reach 0.999;
  - every N user: swap score, readout of every thought, first logged use step, and the same seed in R4;
  - the readout of every thought of N's users, and of R4's users in the same cells (from R5 arm F);
  - an exact one-sided McNemar test of N against R4 on the same seeds (users against non-users), descriptive;
  - use by shape (as many layers as hops, or more), in R9 and in R7 arm I, exploratory;
  - every thought model trained without the curriculum in a setting its no-thought models solve
    (R7 arm I and R9 arm N), pooled, and the same 116 seeds in R4 (with the curriculum), with an exact
    one-sided McNemar test;
  - accuracy, swap score and mean-ablation ranges for N, by status;
  - the 250-step main-phase log of N;
  - compute (wall-clock seconds summed over runs).
"""
import json
import os
import sys
from collections import Counter

from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from describe_r8 import load, isr_any, status, rng, readout_pattern, main_log, by_status, cell_of, seed_of  # noqa: E402
from analyze_r8 import first_use_step  # noqa: E402

SOLVED = 0.999


def r4_name(n):
    return n.replace("_nocur", "")


def describe(root, r4dir, r7dir, r5dir):
    N, NB = (load(os.path.join(root, a, "runs")) for a in ("N", "NB"))
    R4 = load(os.path.join(r4dir, "runs"))
    I = load(os.path.join(r7dir, "I", "runs"))
    an = json.load(open(os.path.join(root, "analysis_r9.json")))
    out = {}

    # ---- NB: need without the curriculum
    nb = {}
    for c in sorted({cell_of(n) for n in NB}):
        runs = {n: r for n, r in NB.items() if cell_of(n) == c}
        accs = [r["acc_at_kstar"] for r in runs.values()]
        r4 = [R4[r4_name(n)]["acc_at_kstar"] for n in runs if r4_name(n) in R4]
        nb[c] = {"accuracy": rng(accs), "mean_b": an["need_without_curriculum"][c]["b_no_curriculum"],
                 "distance_to_0.999_boundary": an["need_without_curriculum"][c]["b_no_curriculum"] - SOLVED,
                 "runs_at_or_above_0.999": sum(a >= SOLVED for a in accs),
                 "runs_at_1.0": sum(a == 1.0 for a in accs),
                 "hit_20000_cap": sum(not r["curriculum_log"][-1]["mastered"] for r in runs.values()),
                 "R4_same_seeds_accuracy": rng(r4),
                 "R4_same_seeds_at_or_above_0.999": sum(a >= SOLVED for a in r4)}
    out["NB_by_cell"] = nb

    # ---- every N user, next to the same seed in R4
    users = []
    for n, r in N.items():
        if status(r) != "use":
            continue
        k = r["config"]["kstar"]
        q = R4.get(r4_name(n))
        users.append({"run": n, "swap_score": isr_any(r), "acc": r["acc_at_kstar"],
                      "readout_by_thought": [r["isr_cross"][str(j)]["m_hat"] for j in range(1, k + 1)],
                      "first_logged_use_step": first_use_step(r.get("main_isr_log", [])),
                      "NB_acc_same_seed": NB.get(n.replace("_latent_", "_baseline_"), {}).get("acc_at_kstar"),
                      "R4": status(q), "R4_swap_score": isr_any(q) if q else None})
    out["N_users"] = sorted(users, key=lambda x: x["run"])
    out["N_readout_all_thoughts_users"] = readout_pattern([r for r in N.values() if status(r) == "use"])
    F = load(os.path.join(r5dir, "F_cross_r4"))  # R5 arm F: readouts of the saved R4 models
    out["R4_readout_all_thoughts_users_same_cells (R5 arm F)"] = readout_pattern(
        [{"config": R4[r4_name(n)]["config"], "isr_cross": F[r4_name(n)]["isr_cross"]} for n in N
         if r4_name(n) in R4 and r4_name(n) in F and status(R4[r4_name(n)]) == "use"])

    # ---- N against R4 on the same seeds (descriptive McNemar, users against non-users among converged pairs)
    pairs = [(status(r), status(R4.get(r4_name(n)))) for n, r in N.items()]
    pairs = [(a, b) for a, b in pairs if a in ("use", "middle", "bypass") and b in ("use", "middle", "bypass")]
    only_r4 = sum(a != "use" and b == "use" for a, b in pairs)
    only_n = sum(a == "use" and b != "use" for a, b in pairs)
    out["N_vs_R4_mcnemar_descriptive"] = {
        "pairs": len(pairs), "use_in_R4_only": only_r4, "use_in_N_only": only_n,
        "use_in_both": sum(a == "use" and b == "use" for a, b in pairs),
        "one_sided_exact_p (fewer users in N)": float(binom.cdf(only_n, only_r4 + only_n, 0.5))}
    out["R4_users_by_N_status"] = dict(Counter(a for a, b in pairs if b == "use"))
    out["R4_users_swap_score_by_N_status"] = {
        lab: rng([isr_any(R4[r4_name(n)]) for n, r in N.items()
                  if status(r) == lab and r4_name(n) in R4 and status(R4[r4_name(n)]) == "use"])
        for lab in ("use", "bypass")}

    # ---- shape: as many layers as hops (L = k) or more (L > k), exploratory
    shape = Counter()
    for src, runs in (("R9_N", N), ("R7_I", I)):
        for n, r in runs.items():
            L, k = r["config"]["L"], r["config"]["kstar"]
            shape[(src, "L=k" if L == k else "L>k", status(r))] += 1
    out["use_by_shape_without_curriculum"] = {
        f"{s} {sh}": {st: c for (s2, sh2, st), c in sorted(shape.items()) if (s2, sh2) == (s, sh)}
        for s, sh in sorted({(s, sh) for s, sh, _ in shape})}

    # ---- every thought model without the curriculum where its no-thought models solve the setting
    pooled = Counter(status(r) for r in I.values()) + Counter(status(r) for r in N.values())
    out["solved_settings_without_curriculum_pooled_R7_I_and_R9_N"] = dict(pooled)

    # ---- pooled with R7 arm I (the same R4 seeds, three more solved settings), post hoc
    rows7 = json.load(open(os.path.join(r7dir, "analysis_r7.json")))["runs"]
    with_c = sum(x["R4"] == "use" for x in rows7) + sum(b == "use" for a, b in pairs)
    without_c = sum(x["I"] == "use" for x in rows7) + sum(a == "use" for a, b in pairs)
    only_with = sum(x["R4"] == "use" and x["I"] != "use" for x in rows7) + only_r4
    only_without = sum(x["I"] == "use" and x["R4"] != "use" for x in rows7) + only_n
    out["pooled_R7_I_and_R9_N_vs_R4_same_seeds"] = {
        "seeds": len(rows7) + len(pairs), "use_with_curriculum_R4": with_c, "use_without_curriculum": without_c,
        "use_only_with": only_with, "use_only_without": only_without,
        "one_sided_exact_p (fewer users without)": float(binom.cdf(only_without, only_with + only_without, 0.5))}

    out["N_by_status"] = by_status(list(N.values()))
    out["N_main_phase_log"] = main_log(list(N.values()))

    secs = {a: sum(r.get("wallclock_s", 0.0) for r in runs.values()) for a, runs in (("N", N), ("NB", NB))}
    out["compute_cpu_hours"] = {"by_arm": {a: round(s / 3600, 2) for a, s in secs.items()},
                                "total": round(sum(secs.values()) / 3600, 2)}
    return out


def main():
    root = os.path.join(ROOT, "results_r9")
    res = describe(root, os.path.join(ROOT, "results_r4"), os.path.join(ROOT, "results_r7"),
                   os.path.join(ROOT, "results_r5"))
    with open(os.path.join(root, "descriptive_r9.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
