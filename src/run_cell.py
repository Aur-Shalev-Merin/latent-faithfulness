"""Train and evaluate one grid cell (L, k*, cond, seed); write one JSON file.

Usage: python src/run_cell.py --L 2 --kstar 4 --cond latent --seed 0
"""
import argparse
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task import chance  # noqa: E402
from train import Config, build_model, train, accuracy, gen_for, n_thoughts  # noqa: E402
import metrics  # noqa: E402

CONVERGE_AT = 0.95
N_EVAL = 4000
N_PAIRS = 2000


def run_name(L, kstar, cond, seed, extra=0, tag=""):
    s = f"L{L}_k{kstar}_{cond}_s{seed}"
    if extra:
        s += f"_x{extra}"
    if tag:
        s += f"_{tag}"
    return s


def run(cfg, out_dir, model_dir=None, n_eval=N_EVAL, n_pairs=N_PAIRS, tag="", log=print, cross_pairs=0):
    t0 = time.time()
    model, info = train(cfg, log=log)
    k = cfg.kstar
    res = {
        "name": run_name(cfg.L, k, cfg.cond, cfg.seed, cfg.extra_thoughts, tag),
        "config": cfg.to_dict(),
        "eff_seed": cfg.eff_seed(),
        "init_eff": cfg.init_eff(),
        "data_eff": cfg.data_eff(),
        "env": {"torch": torch.__version__, "python": platform.python_version(),
                "device": "cpu", "threads": torch.get_num_threads(), "host": platform.node()},
        "steps": info["steps"],
        "reached_final_stage": info["reached_final_stage"],
        "curriculum_log": info["curriculum_log"],
        "wallclock_train_s": info["wallclock_train_s"],
    }
    for key in ("warm_start_acc", "extra_isr_log", "main_isr_log", "mix_check"):     # R5-R7 only
        if key in info:
            res[key] = info[key]
    acc = accuracy(model, cfg, k, n_eval, gen_for(cfg.data_eff(), "eval"))
    res["acc_at_kstar"] = acc
    res["n_eval"] = n_eval
    res["converged"] = bool(acc >= CONVERGE_AT)
    res["chance_at_kstar"] = chance(k, cfg.N, gen=torch.Generator().manual_seed(12345))
    g = gen_for(cfg.data_eff(), "eval")
    res["acc_by_k"] = {str(kk): accuracy(model, cfg, kk, 2000, g) for kk in range(1, k + 1)}

    if cfg.cond == "latent":
        T = n_thoughts(cfg, k)
        res["identity_patch"] = metrics.identity_patch_check(model, cfg, k, 500, gen_for(cfg.data_eff(), "ablation"))
        gp = gen_for(cfg.data_eff(), "pairs")
        res["isr"], res["isr_outcomes"], res["isr_detail"] = {}, {}, {}
        for j in range(1, T + 1):
            r = metrics.isr(model, cfg, k, j, n_pairs, gp)
            res["isr"][str(j)] = r["isr"]
            res["isr_outcomes"][str(j)] = r["outcomes"]
            res["isr_detail"][str(j)] = {kk: v for kk, v in r.items() if kk not in ("isr", "outcomes")}
        res["isr_first"] = res["isr"]["1"]
        res["isr_mean"] = sum(res["isr"].values()) / T
        ab = metrics.ablations(model, cfg, k, n_eval, gen_for(cfg.data_eff(), "ablation"))
        res["ablation_clean_acc"] = ab["clean"]
        res["ablation_mean"] = ab["mean"]
        res["ablation_zero"] = ab["zero"]
        res["ablation_mean_drop"] = {j: ab["clean"] - v for j, v in ab["mean"].items()}
        res["ablation_zero_drop"] = {j: ab["clean"] - v for j, v in ab["zero"].items()}
        pr = metrics.probe(model, cfg, k, gen_for(cfg.data_eff(), "probe"))
        res["probe"] = pr["table"]
        res["probe_majority_baseline"] = pr["majority_baseline"]
        at = metrics.attn_to_x(model, cfg, k, 2000, gen_for(cfg.data_eff(), "attn"))
        res["attn_to_x"] = at["mean_over_heads"]
        res["attn_to_x_maxhead"] = at["max_over_heads"]
        res["instrumented_forward_maxdiff"] = at["instrumented_forward_maxdiff"]
        if cross_pairs:     # R5: cross-function interchange, after every R1-R4 metric
            gc = gen_for(cfg.data_eff(), "cross")
            res["isr_cross"] = {str(j): metrics.isr_cross(model, cfg, k, j, cross_pairs, gc) for j in range(1, T + 1)}

    if "snapshot_state" in info:
        # R4: also evaluate the end-of-curriculum model (the R1-R3 measurement point) on the same fresh
        # samples and the same patching pairs. Done last, so every final-point metric above is computed
        # exactly as in R1-R3.
        snap = build_model(cfg)
        snap.load_state_dict(info["snapshot_state"])
        snap.eval()
        sres = {"curriculum_steps": info["curriculum_steps"], "wallclock_s": info["wallclock_snapshot_s"],
                "acc_at_kstar": accuracy(snap, cfg, k, n_eval, gen_for(cfg.data_eff(), "eval"))}
        sres["converged"] = bool(sres["acc_at_kstar"] >= CONVERGE_AT)
        if cfg.cond == "latent":
            gp = gen_for(cfg.data_eff(), "pairs")
            sres["isr"] = {str(j): metrics.isr(snap, cfg, k, j, n_pairs, gp)["isr"]
                           for j in range(1, n_thoughts(cfg, k) + 1)}
            sres["isr_max"] = max(sres["isr"].values())
        res["extra_steps"] = cfg.extra_steps
        res["extra_lr_decay"] = cfg.extra_lr_decay
        res["snapshot"] = sres

    res["wallclock_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, res["name"] + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, path)              # atomic: a JSON file exists only for finished runs
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(model_dir, res["name"] + ".pt"))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--kstar", type=int, required=True)
    p.add_argument("--cond", choices=["baseline", "latent"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--extra_thoughts", type=int, default=0)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--max_stage_steps", type=int, default=5000)
    p.add_argument("--out", default="results/runs")
    p.add_argument("--model_dir", default="results/models")
    p.add_argument("--tag", default="")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cell_seeded", action="store_true")
    p.add_argument("--extra_steps", type=int, default=0, help="R4: fixed extra training after the curriculum")
    p.add_argument("--extra_lr_decay", action="store_true", help="R4: decay the learning rate to 0 over the extra steps")
    p.add_argument("--init_seed", type=int, default=None, help="R5: seed of the initialisation only")
    p.add_argument("--warm_start", default="", help="R5: start from this saved state dict")
    p.add_argument("--stage_isr_pairs", type=int, default=0, help="R5: ISR at the end of every stage")
    p.add_argument("--extra_isr_every", type=int, default=0, help="R5: ISR every this many extra steps")
    p.add_argument("--extra_isr_pairs", type=int, default=1000)
    p.add_argument("--cross_pairs", type=int, default=0, help="R5: cross-function interchange pairs per thought")
    p.add_argument("--block_start", action="store_true", help="R6: hide x, H_k, BOT from positions after the prompt")
    p.add_argument("--release_check", action="store_true", help="R6: with --warm_start, also measure with the block on")
    p.add_argument("--no_curriculum", choices=["", "fixed", "mix"], default="",
                   help="R7: one stage from step 0, every batch at k* (fixed) or k ~ U{1..k*} (mix)")
    p.add_argument("--isr_every", type=int, default=0, help="R7: accuracy and ISR at k* every this many main-phase steps")
    p.add_argument("--isr_every_pairs", type=int, default=500)
    p.add_argument("--mix_routes", action="store_true", help="R7: alternate erased-thought and blocked steps")
    p.add_argument("--erase_check", action="store_true", help="R7: with --warm_start, also measure with thoughts erased")
    p.add_argument("--coconut", action="store_true", help="R10: Coconut's curriculum (written steps replaced by thoughts)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cfg = Config(L=a.L, kstar=a.kstar, cond=a.cond, seed=a.seed, d=a.d,
                 extra_thoughts=a.extra_thoughts, max_steps=a.max_steps,
                 max_stage_steps=a.max_stage_steps, cell_seeded=a.cell_seeded, extra_steps=a.extra_steps,
                 extra_lr_decay=a.extra_lr_decay, init_seed=a.init_seed, warm_start=a.warm_start,
                 stage_isr_pairs=a.stage_isr_pairs, extra_isr_every=a.extra_isr_every,
                 extra_isr_pairs=a.extra_isr_pairs, block_start=a.block_start, release_check=a.release_check,
                 no_curriculum=a.no_curriculum, isr_every=a.isr_every, isr_every_pairs=a.isr_every_pairs,
                 mix_routes=a.mix_routes, erase_check=a.erase_check, coconut=a.coconut)
    r = run(cfg, a.out, a.model_dir, tag=a.tag, cross_pairs=a.cross_pairs)
    line = (f"{r['name']}: acc={r['acc_at_kstar']:.3f} chance={r['chance_at_kstar']:.3f} "
            f"converged={r['converged']} steps={r['steps']} {r['wallclock_s']:.0f}s")
    if a.cond == "latent" and not os.environ.get("QUIET_ISR"):
        line += f" ISR_first={r['isr_first']:.3f} ISR_mean={r['isr_mean']:.3f}"
    print("RESULT " + line, flush=True)


if __name__ == "__main__":
    main()
