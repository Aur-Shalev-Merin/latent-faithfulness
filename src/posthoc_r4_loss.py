"""POST HOC (not preregistered), prompted by reviewer feedback after R6. Three questions about the fully
trained R4 models in zone P (settings the no-thought model solves, b >= 0.999):

1. Loss, not accuracy. Gradients see the loss. Do thought users reach a lower final cross-entropy than
   bypassers, or than the no-thought model of the same seed? Measured at k* and on the training mixture
   (k ~ U{1..k*}, equal weight per k) on fresh samples from a stream used nowhere else.
2. The two routes, seen in attention. From the answer position (EOT): attention mass on the start node x
   and on the thought positions (largest per-head mean over layers, as attn_to_x_maxhead in R4).
3. Does early learning speed predict use? Steps in curriculum stage 1 (and in total), from the R4 records.

Writes results_r4/posthoc_loss_attention.json. Usage: python src/posthoc_r4_loss.py [--n 10000]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import ThoughtModel  # noqa: E402
from task import make_batch  # noqa: E402
from analyze_r5 import status, isr_any  # noqa: E402

R4 = os.path.join(ROOT, "results_r4")
SEED_BASE = 31_337_000          # a stream used by no other measurement in this repository


def load(L, path):
    m = ThoughtModel(10, 64, L, 4)
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


@torch.no_grad()
def ce(model, k, T, n, gen, chunk=5000):
    tot, correct = 0.0, 0
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        prompt, hops = make_batch(m, k, 10, gen)
        logits, _ = model(prompt, T)
        tot += F.cross_entropy(logits, hops[:, -1], reduction="sum").item()
        correct += (logits.argmax(-1) == hops[:, -1]).sum().item()
    return tot / n, correct / n


@torch.no_grad()
def eot_attention(model, k, n, gen):
    prompt, _ = make_batch(n, k, 10, gen)
    _, _, attn, _, _ = model.forward_with_attn(prompt, k)
    P, X = model.lay.PROMPT_LEN, model.lay.X_POS
    to_x, to_th = [], []
    for w in attn:                                  # (B, H, S, S); EOT is the last row
        row = w[:, :, -1, :].mean(0)                # (H, S): per-head mean over samples
        to_x.append(row[:, X].max().item())
        to_th.append(row[:, P:P + k].sum(-1).max().item())
    return max(to_x), max(to_th)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--attn_n", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(R4, "posthoc_loss_attention.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    cells = json.load(open(os.path.join(R4, "analysis_r4.json")))["primary"]["zone_P_cells"]
    rows = []
    for c in cells:
        L, k = int(c[1]), int(c[3])
        for s in range(400, 420):
            name = f"L{L}_k{k}_latent_s{s}"
            rl = json.load(open(os.path.join(R4, "runs", name + ".json")))
            rb = json.load(open(os.path.join(R4, "runs", f"L{L}_k{k}_baseline_s{s}.json")))
            ml = load(L, os.path.join(R4, "models", name + ".pt"))
            mb = load(L, os.path.join(R4, "models", f"L{L}_k{k}_baseline_s{s}.pt"))
            row = {"cell": c, "L": L, "k": k, "seed": s, "status": status(isr_any(rl["isr"]), rl["converged"]),
                   "isr_any": isr_any(rl["isr"]), "acc_latent": rl["acc_at_kstar"], "acc_baseline": rb["acc_at_kstar"],
                   "stage1_steps": rl["curriculum_log"][0]["stage_steps"],
                   "curriculum_steps": rl["snapshot"]["curriculum_steps"]}
            for lab, m, T in (("latent", ml, k), ("baseline", mb, 0)):
                g = torch.Generator().manual_seed(SEED_BASE + 1000 * s + 10 * L + k)   # same samples for both
                row[f"ce_kstar_{lab}"], row[f"acc_kstar_{lab}"] = ce(m, k, T if lab == "baseline" else k, a.n, g)
                mix = []
                for kk in range(1, k + 1):
                    gk = torch.Generator().manual_seed(SEED_BASE + 500_000 + 1000 * s + 10 * L + kk)
                    mix.append(ce(m, kk, kk if lab == "latent" else 0, a.n // 2, gk)[0])
                row[f"ce_mix_{lab}"] = float(np.mean(mix))
            ga = torch.Generator().manual_seed(SEED_BASE + 900_000 + s)
            row["eot_attn_x"], row["eot_attn_thoughts"] = eot_attention(ml, k, a.attn_n, ga)
            rows.append(row)
            print(f"{name} {row['status']:13s} ce*={row['ce_kstar_latent']:.2e} base={row['ce_kstar_baseline']:.2e} "
                  f"attn x={row['eot_attn_x']:.2f} th={row['eot_attn_thoughts']:.2f}", flush=True)
    out = {"note": "POST HOC, not preregistered. Fully trained R4 models (after the 3,000 extra steps), zone P.",
           "n_samples": a.n, "rows": rows, "summary": summarize(rows)}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1))


def _med(v):
    return {"n": len(v), "median": float(np.median(v)) if v else None,
            "q25": float(np.percentile(v, 25)) if v else None, "q75": float(np.percentile(v, 75)) if v else None}


def summarize(rows):
    S = {}
    groups = {"use": [r for r in rows if r["status"] == "use"], "bypass": [r for r in rows if r["status"] == "bypass"],
              "middle": [r for r in rows if r["status"] == "middle"]}
    for key in ("ce_kstar", "ce_mix"):
        S[key] = {g: _med([r[f"{key}_latent"] for r in v]) for g, v in groups.items()}
        S[key]["no_thought_all"] = _med([r[f"{key}_baseline"] for r in rows])
        u, b = [r[f"{key}_latent"] for r in groups["use"]], [r[f"{key}_latent"] for r in groups["bypass"]]
        S[key]["users_vs_bypassers_mannwhitney_p"] = float(stats.mannwhitneyu(u, b).pvalue) if u and b else None
        # within-cell: share of (user, bypasser) pairs in the same cell where the user has the lower loss
        wins = tot = 0
        for c in sorted({r["cell"] for r in rows}):
            uu = [r[f"{key}_latent"] for r in groups["use"] if r["cell"] == c]
            bb = [r[f"{key}_latent"] for r in groups["bypass"] if r["cell"] == c]
            wins += sum(x < y for x in uu for y in bb)
            tot += len(uu) * len(bb)
        S[key]["within_cell_user_lower_than_bypasser_share"] = wins / tot if tot else None
        for g, v in groups.items():          # paired with the no-thought model of the same seed
            d = [r[f"{key}_latent"] - r[f"{key}_baseline"] for r in v]
            S[key][f"{g}_lower_than_own_no_thought_share"] = float(np.mean([x < 0 for x in d])) if d else None
            S[key][f"{g}_minus_no_thought_median"] = float(np.median(d)) if d else None
            S[key][f"{g}_vs_no_thought_wilcoxon_p"] = float(stats.wilcoxon(d).pvalue) if len(d) > 5 else None
        S[key]["by_cell"] = {c: {g: (float(np.median([r[f"{key}_latent"] for r in v if r["cell"] == c]))
                                     if any(r["cell"] == c for r in v) else None) for g, v in groups.items()}
                             | {"no_thought": float(np.median([r[f"{key}_baseline"] for r in rows if r["cell"] == c]))}
                             for c in sorted({r["cell"] for r in rows})}
    S["eot_attention"] = {g: {"to_x": _med([r["eot_attn_x"] for r in v]), "to_thoughts": _med([r["eot_attn_thoughts"] for r in v])}
                          for g, v in groups.items()}
    S["stage1_steps"] = {g: _med([r["stage1_steps"] for r in v]) for g, v in groups.items()}
    S["curriculum_steps"] = {g: _med([r["curriculum_steps"] for r in v]) for g, v in groups.items()}
    u = [r["stage1_steps"] for r in groups["use"]]
    b = [r["stage1_steps"] for r in groups["bypass"]]
    S["stage1_users_vs_bypassers_mannwhitney_p"] = float(stats.mannwhitneyu(u, b).pvalue)
    S["stage1_at_floor_share"] = float(np.mean([r["stage1_steps"] == min(x["stage1_steps"] for x in rows) for r in rows]))
    # use rate by stage-1 length, pooled
    S["use_rate_by_stage1_steps"] = {str(v): {"n": sum(r["stage1_steps"] == v for r in rows),
                                              "use": sum(r["stage1_steps"] == v and r["status"] == "use" for r in rows)}
                                     for v in sorted({r["stage1_steps"] for r in rows})}
    return S


if __name__ == "__main__":
    main()
