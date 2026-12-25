"""Exploration after round 12 (EXPLORE_FORCED.md): is there a way to train GPT-2 so that it learns round 12's task
with the name hidden from everything after the first thought? Off-grid seed, accuracy only; no use is measured.

Round 12 moved to the next stage after 5 epochs whether or not the last one was learned. Here a stage ends only when
it is mastered: 0.90 on 500 held-out questions (with the name hidden, from stage 1 on), checked after every epoch.

  1  mastery: as round 12's arm F, with that rule.
  2  ramp: also, in stage 1 the name is hidden in a growing share of the examples: 10% in the first epoch, 100%
     from the tenth.
  3  hint: also, in stage 1 thought 1 is trained to predict (through the LM head) the first token of the node the
     first written step leads to. Once stage 1 is mastered the hint is dropped, and it must be mastered again
     without it.

Caps: 15 epochs for stage 0, 25 for stage 1 (25 more after the hint is dropped), 15 for each later stage. A recipe
fails at the first stage that hits its cap, and stops there. It succeeds if stage 5 is mastered.

Usage: python src/explore_forced.py --recipe 1 --out FILE --model_dir GPT2 --ckpt FILE [--level A]
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r12 as M  # noqa: E402
import r12_data as D  # noqa: E402
from r11_coconut import git_commit, left_pad, right_pad, rng_state, set_rng_state, shard_denominators  # noqa: E402

SEED, HELD, N_HELD, MASTERED = 997, 9, 250, 0.90
CAPS = {0: 15, 1: 25, 2: 15, 3: 15, 4: 15, 5: 15}
RAMP = 10


def share_hidden(recipe, stage, epoch_in_stage):
    if stage == 0:
        return 0.0
    return min((epoch_in_stage + 1) / RAMP, 1.0) if recipe >= 2 and stage == 1 else 1.0


def step(model, fmt, qs, k, hidden, hint, micro, amp, device, batch=M.BATCH, shard=M.SHARD):
    """Gradients of one step. hidden: one bool per question. hint: add the loss on thought 1."""
    ex = [fmt.example(q, k) for q in qs]
    den, value = shard_denominators([len(s) - 1 for _, s in ex], batch, shard), 0.0
    for s in range(0, len(qs), micro):
        sub = ex[s:s + micro]
        q, qm = left_pad([p for p, _ in sub], fmt.eos, device)
        a, am = right_pad([x for _, x in sub], fmt.eos, device)
        hide = torch.tensor([fmt.n_hidden * h for h in hidden[s:s + micro]], device=device)
        with amp():
            ce, th = M.token_ce(model, q, qm, a, am, k, hide)
            loss = (ce.sum(1) / torch.tensor(den[s:s + micro], device=device, dtype=torch.float32)).sum()
            total = loss
            if hint:
                node = [fmt.enc(" " + x["steps"][0].rstrip(".").split()[-1])[0] for x in qs[s:s + micro]]
                total = loss + F.cross_entropy(model.lm_head(th[0][:, 0]).float(), torch.tensor(node, device=device)) * len(sub) / batch
        total.backward()
        value += loss.item()
    return value


def explore(recipe, out, tok, model_dir=None, config=None, ckpt=None, level="A", micro=32, precision="bf16", device="cuda",
            batch=M.BATCH, shard=M.SHARD, n_graphs=M.N_GRAPHS, n_held=N_HELD, caps=None, mastered=MASTERED, log=print):
    caps, kind = caps or CAPS, device.split(":")[0]
    model, fmt = M.build_model("pretrained", SEED, tok, model_dir, config).to(device), M.Fmt(tok)
    amp = ((lambda: torch.autocast(kind, dtype=torch.bfloat16)) if precision == "bf16" else (lambda: torch.autocast(kind, enabled=False)))
    held = D.dataset(HELD, n_held, level)[1]
    st = {"recipe": recipe, "level": level, "seed": SEED, "stage": 0, "in_stage": 0, "epoch": 0, "hint": recipe == 3,
          "log": [], "outcome": None, "commit": git_commit()}
    torch.manual_seed(SEED)
    if ckpt and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        set_rng_state(c["rng"])
        st = c["state"]
        log(f"resumed at epoch {st['epoch']}")
    while st["outcome"] is None:
        t0, k = time.time(), st["stage"]
        hint, share = st["hint"] and k == 1, share_hidden(recipe, k, st["in_stage"])
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=M.WD)
        qs, r, losses = M.epoch_questions(SEED, st["epoch"], n_graphs, level), random.Random(SEED * 7 + st["epoch"]), []
        for b in range(2 * n_graphs // batch):
            opt.zero_grad(set_to_none=True)
            losses.append(step(model, fmt, qs[b * batch:(b + 1) * batch], k, [r.random() < share for _ in range(batch)], hint,
                               micro, amp, device, batch, shard))
            opt.step()
        model.eval()
        acc = M.accuracy(model, fmt, held, k, k, hidden=k >= 1)
        st["epoch"] += 1
        st["in_stage"] += 1
        st["log"].append({"epoch": st["epoch"], "stage": k, "share_hidden": share, "hint": hint, "loss": sum(losses) / len(losses),
                          "acc": acc, "sec": time.time() - t0})
        log(f"recipe {recipe} epoch {st['epoch']} stage {k} hidden {share:.1f} hint {hint} loss {st['log'][-1]['loss']:.4f} acc {acc:.3f}")
        if acc >= mastered and share in (0.0, 1.0):
            if hint:
                st["hint"], st["in_stage"] = False, RAMP       # stay in stage 1, all hidden, without the hint
            elif k == M.T:
                st["outcome"] = "learned"
            else:
                st["stage"], st["in_stage"] = k + 1, 0
        elif st["in_stage"] >= caps[k] + (RAMP if recipe == 3 and k == 1 and not st["hint"] else 0):
            st["outcome"] = f"stuck at stage {k}"
        with open(out + ".tmp", "w") as f:
            json.dump(st, f, indent=1)
        os.replace(out + ".tmp", out)
        if ckpt:
            torch.save({"model": model.state_dict(), "rng": rng_state(), "state": st}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    log(f"recipe {recipe}: {st['outcome']}")
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--out", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", default="A", choices=["A", "B"])
    a = p.parse_args()
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for x in (a.out, a.ckpt):
        os.makedirs(os.path.dirname(x), exist_ok=True)
    explore(a.recipe, a.out, GPT2TokenizerFast.from_pretrained(a.model_dir), a.model_dir, ckpt=a.ckpt, level=a.level,
            log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
