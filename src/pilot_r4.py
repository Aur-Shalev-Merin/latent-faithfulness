"""R4 calibration pilot: how much extra training makes the no-thought baseline a stable yardstick?

BASELINES ONLY. No latent (thought) model is trained here, so the pilot carries no
information about thought use. Its only jobs are to fix the extra-training budget E
for PREREG_R4 and to check the compute estimate.

Each run trains exactly as in R1-R3 to the end of the curriculum, then continues for
5,000 extra steps at the final stage, logging accuracy at k* on 2,000 fresh samples
every 250 extra steps.

Runs:
  Set A - the weakest R3 baselines in multi-step cells (R3 seeds, re-run deterministically,
          then extended): L3k2 s313, L4k2 s303, L5k2 s301, L6k2 s308, L4k3 s317, L6k4 s310.
          Their end-of-curriculum accuracy must reproduce R3 exactly (determinism check).
  Set B - harder multi-step cells not run in R3, fresh seeds 900-902: L2k2, L3k3, L4k4, L5k4.

Rule for E, fixed before the pilot is run:
  Candidates E in {1000, 2000, 3000, 5000}. a(E) = logged accuracy after E extra steps.
  E is the smallest candidate such that
    (i)  every Set-A run has a(E) >= a(5000) - 0.002, and
    (ii) the median over Set-B runs of a(5000) - a(E) is <= 0.005.
  If no candidate below 5000 qualifies, E = 5000.

Usage: python src/pilot_r4.py [--workers 4]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import Config, accuracy, build_model, gen_for, train  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results_r4", "pilot")
EXTRA, LOG_EVERY = 5000, 250
CANDIDATES = [1000, 2000, 3000, 5000]
SET_A = [(3, 2, 313), (4, 2, 303), (5, 2, 301), (6, 2, 308), (4, 3, 317), (6, 4, 310)]
SET_B = [(L, k, s) for L, k in [(2, 2), (3, 3), (4, 4), (5, 4)] for s in (900, 901, 902)]


def one(L, k, s, tag):
    torch.set_num_threads(1)
    cfg = Config(L=L, kstar=k, cond="baseline", seed=s, cell_seeded=True, extra_steps=EXTRA,
                 extra_log_every=LOG_EVERY, extra_log_n=2000)
    model, info = train(cfg, log=lambda *_: None)
    snap = build_model(cfg)
    snap.load_state_dict(info["snapshot_state"])
    snap.eval()
    res = {"name": f"L{L}_k{k}_baseline_s{s}", "set": tag, "L": L, "kstar": k, "seed": s,
           "eff_seed": cfg.eff_seed(), "curriculum_steps": info["curriculum_steps"],
           "acc_snapshot_eval4000": accuracy(snap, cfg, k, 4000, gen_for(cfg.eff_seed(), "eval")),
           "acc_final_eval4000": accuracy(model, cfg, k, 4000, gen_for(cfg.eff_seed(), "eval")),
           "extra_log": info["extra_log"], "wallclock_train_s": info["wallclock_train_s"],
           "wallclock_snapshot_s": info["wallclock_snapshot_s"]}
    path = os.path.join(OUT, res["name"] + ".json")
    json.dump(res, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    return res


def choose_E(runs):
    def a(r, E):
        return next(x["acc"] for x in r["extra_log"] if x["extra_step"] == E)
    A = [r for r in runs if r["set"] == "A"]
    B = [r for r in runs if r["set"] == "B"]
    table = {}
    for E in CANDIDATES:
        ok_a = all(a(r, E) >= a(r, EXTRA) - 0.002 for r in A)
        gaps = sorted(a(r, EXTRA) - a(r, E) for r in B)
        med_b = gaps[len(gaps) // 2] if len(gaps) % 2 else 0.5 * (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2])
        table[E] = {"setA_all_within_0.002": ok_a, "setB_median_gap": med_b, "qualifies": ok_a and med_b <= 0.005}
    E = next((E for E in CANDIDATES if table[E]["qualifies"]), EXTRA)
    return E, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(L, k, s, "A") for L, k, s in SET_A] + [(L, k, s, "B") for L, k, s in SET_B]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, f"L{j[0]}_k{j[1]}_baseline_s{j[2]}.json"))]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, *j): j for j in sorted(jobs, key=lambda j: -j[0] * j[1])}
        for f in as_completed(futs):
            r = f.result()
            print(f"{r['name']} ({r['set']}): snapshot {r['acc_snapshot_eval4000']:.4f} -> final "
                  f"{r['acc_final_eval4000']:.4f}, curriculum {r['curriculum_steps']} steps, "
                  f"{r['wallclock_train_s']:.0f}s (elapsed {(time.time() - t0) / 60:.1f}m)", flush=True)
    runs = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")
            and f.startswith("L")]
    E, table = choose_E(runs)
    json.dump({"E": E, "rule_table": table, "n_runs": len(runs)}, open(os.path.join(OUT, "pilot_choice.json"), "w"),
              indent=1)
    print("pilot: finished; E =", E, json.dumps(table))


if __name__ == "__main__":
    main()
