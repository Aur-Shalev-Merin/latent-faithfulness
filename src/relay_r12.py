"""Diagnostic run after round 12's pilots (REPORT_R12.md): can a tiny model learn, with round 12's code, to
repeat a hidden name through its thoughts? CPU, about a minute.

Usage: python src/relay_r12.py GPT2_TOKENIZER_DIR N_THOUGHTS HIDDEN(0/1) LR
"""
import os
import random
import sys
import time

import torch
from transformers import GPT2Config, GPT2TokenizerFast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r12 as M  # noqa: E402
import r12_data as D  # noqa: E402

k, hidden, lr = int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4])
tok, rng = GPT2TokenizerFast.from_pretrained(sys.argv[1]), random.Random(0)


def question():
    n = rng.choice(D.PEOPLE)
    return {"visible": "which one is", "asked": f" {n}?\n", "steps": [], "answer": n, "wrong": "x"}


model = M.build_model("random", 0, tok, config=GPT2Config(n_embd=64, n_layer=2, n_head=2, resid_pdrop=0, embd_pdrop=0,
                                                          attn_pdrop=0))
fmt, opt = M.Fmt(tok), torch.optim.AdamW(model.parameters(), lr=lr)
t, step, losses = time.time(), 0, []
while time.time() - t < 65:
    opt.zero_grad()
    v = M.train_step(model, fmt, [question() for _ in range(16)], k, k, hidden, 16,
                     lambda: torch.autocast("cpu", enabled=False), "cpu", 16, 16)
    opt.step()
    step += 1
    if step % 300 == 0:
        losses.append(round(v, 2))
model.eval()
print(f"thoughts {k}, hidden {hidden}, lr {lr}: {step} steps, loss {losses}, accuracy "
      f"{M.accuracy(model, fmt, [question() for _ in range(100)], k, k, hidden)}")
