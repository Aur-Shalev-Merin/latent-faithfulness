"""R5 arm F: cross-function interchange on the saved round-4 latent models (no training).

For every R4 latent run, load its final model, check that it reproduces the stored accuracy at k*
exactly, and measure the cross-function interchange (metrics.isr_cross) at every thought on 2,000 pairs.
Writes one JSON per run. Resumable: runs with an existing JSON are skipped.

Usage: python src/cross_r4.py --out results_r5/F_cross_r4 [--cells 4:3 6:4] [--pairs 2000]
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import Config, build_model, accuracy, gen_for  # noqa: E402
import metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(run_json, model_dir, pairs):
    r = json.load(open(run_json))
    cfg = Config(**r["config"])
    model = build_model(cfg)
    model.load_state_dict(torch.load(os.path.join(model_dir, r["name"] + ".pt")))
    model.eval()
    k = cfg.kstar
    acc = accuracy(model, cfg, k, r["n_eval"], gen_for(cfg.data_eff(), "eval"))
    out = {"name": r["name"], "config": r["config"], "reload_acc": acc, "stored_acc": r["acc_at_kstar"],
           "reload_exact": acc == r["acc_at_kstar"], "isr_same_function": r["isr"], "pairs": pairs}
    g = gen_for(cfg.data_eff(), "cross")
    out["isr_cross"] = {str(j): metrics.isr_cross(model, cfg, k, j, pairs, g) for j in range(1, k + 1)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r4", default=os.path.join(ROOT, "results_r4"))
    p.add_argument("--out", default=os.path.join(ROOT, "results_r5", "F_cross_r4"))
    p.add_argument("--cells", nargs="+", default=None, metavar="L:K")
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    only = None if a.cells is None else {tuple(int(x) for x in c.split(":")) for c in a.cells}
    os.makedirs(a.out, exist_ok=True)
    runs = sorted(glob.glob(os.path.join(a.r4, "runs", "*_latent_*.json")))
    for path in runs:
        c = json.load(open(path))["config"]
        if only is not None and (c["L"], c["kstar"]) not in only:
            continue
        name = os.path.basename(path)[:-5]
        dst = os.path.join(a.out, name + ".json")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        res = one(path, os.path.join(a.r4, "models"), a.pairs)
        res["wallclock_s"] = round(time.time() - t0, 1)
        with open(dst + ".tmp", "w") as fh:
            json.dump(res, fh, indent=1)
        os.replace(dst + ".tmp", dst)
        best = {j: v["m_hat"] for j, v in res["isr_cross"].items()}
        print(f"RESULT {name}: reload_exact={res['reload_exact']} m_hat={best} {res['wallclock_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
