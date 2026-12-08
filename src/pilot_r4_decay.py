"""R4 calibration pilot 2: extra training WITH the learning rate decayed linearly to 0.

BASELINES ONLY, the same 18 baselines as pilot 1 (src/pilot_r4.py). No latent model is
trained, so no thought use is observed.

Why a second pilot: in pilot 1 (constant learning rate, 5,000 extra steps) accuracy kept
fluctuating late in training (e.g. L6_k4_baseline_s310: 0.999 after 2,000 extra steps,
0.952 after 5,000), so a fixed endpoint at a constant learning rate is itself a noisy
yardstick. Pilot 1's rule also had a flaw: E = 5,000 qualified trivially, because each
run was compared with its own value at 5,000.

Here every run trains to the end of the curriculum (identical to pilot 1), then 3,000
extra steps with lr = 1e-3 * (3000 - i + 1) / 3000 at extra step i, logging accuracy at
k* on 2,000 fresh samples every 250 extra steps.

Rule, fixed before this pilot is run. With M = the highest accuracy logged in pilot 1
within the first 3,000 extra steps (constant learning rate), and F = this run's accuracy
at k* on 4,000 fresh eval samples after the decayed 3,000 extra steps:
  (i)   every Set-A run in a k* = 2 cell (L3k2 s313, L4k2 s303, L5k2 s301, L6k2 s308)
        has F >= 0.999;
  (ii)  the median over all 18 runs of F - M is >= -0.003;
  (iii) no run has F < M - 0.01.
If all three hold, R4 uses E = 3,000 with decay. Otherwise R4 uses E = 5,000 with decay
(untested by this pilot; reported as such).

Usage: python src/pilot_r4_decay.py [--workers 4]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_r4 import SET_A, SET_B  # noqa: E402
from train import Config, accuracy, build_model, gen_for, train  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "results_r4", "pilot")
OUT = os.path.join(ROOT, "results_r4", "pilot_decay")
EXTRA, LOG_EVERY = 3000, 250
SET_A_K2 = {(3, 2, 313), (4, 2, 303), (5, 2, 301), (6, 2, 308)}


def one(L, k, s, tag):
    torch.set_num_threads(1)
    cfg = Config(L=L, kstar=k, cond="baseline", seed=s, cell_seeded=True, extra_steps=EXTRA, extra_lr_decay=True,
                 extra_log_every=LOG_EVERY, extra_log_n=2000)
    model, info = train(cfg, log=lambda *_: None)
    snap = build_model(cfg)
    snap.load_state_dict(info["snapshot_state"])
    snap.eval()
    res = {"name": f"L{L}_k{k}_baseline_s{s}", "set": tag, "L": L, "kstar": k, "seed": s,
           "eff_seed": cfg.eff_seed(), "curriculum_steps": info["curriculum_steps"],
           "acc_snapshot_eval4000": accuracy(snap, cfg, k, 4000, gen_for(cfg.eff_seed(), "eval")),
           "acc_final_eval4000": accuracy(model, cfg, k, 4000, gen_for(cfg.eff_seed(), "eval")),
           "extra_log": info["extra_log"], "wallclock_train_s": info["wallclock_train_s"]}
    path = os.path.join(OUT, res["name"] + ".json")
    json.dump(res, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    return res


def decide(runs):
    rows, ok_i = [], True
    for r in runs:
        p1 = json.load(open(os.path.join(P1, r["name"] + ".json")))
        M = max(x["acc"] for x in p1["extra_log"] if x["extra_step"] <= EXTRA)
        F = r["acc_final_eval4000"]
        rows.append({"name": r["name"], "F": F, "M": M, "F_minus_M": F - M,
                     "snapshot_matches_pilot1": r["acc_snapshot_eval4000"] == p1["acc_snapshot_eval4000"]})
        if (r["L"], r["kstar"], r["seed"]) in SET_A_K2 and F < 0.999:
            ok_i = False
    d = [x["F_minus_M"] for x in rows]
    crit = {"i_setA_k2_all_ge_0.999": ok_i, "ii_median_F_minus_M": float(np.median(d)),
            "ii_holds": bool(np.median(d) >= -0.003), "iii_min_F_minus_M": float(min(d)),
            "iii_holds": bool(min(d) >= -0.01)}
    E = 3000 if (crit["i_setA_k2_all_ge_0.999"] and crit["ii_holds"] and crit["iii_holds"]) else 5000
    return E, crit, rows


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
                  f"{r['acc_final_eval4000']:.4f}, {r['wallclock_train_s']:.0f}s "
                  f"(elapsed {(time.time() - t0) / 60:.1f}m)", flush=True)
    runs = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("L")
            and f.endswith(".json")]
    E, crit, rows = decide(runs)
    json.dump({"E": E, "lr_decay": True, "criteria": crit, "runs": rows}, open(os.path.join(OUT, "pilot_choice.json"), "w"),
              indent=1)
    print("pilot2: finished; E =", E, json.dumps(crit))


if __name__ == "__main__":
    main()
