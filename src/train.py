"""Adaptive-curriculum training loop (same rule as the starter code).

Stage kmax = 1..K samples k ~ Uniform{1..kmax}. Every `check_every` steps the
accuracy at kmax is measured on `check_n` fresh samples; the stage ends when it
reaches `advance_at`, when the stage hits `max_stage_steps`, or when training
hits `max_steps`. Training ends after stage K (or at `max_steps`).

R4 only: with `extra_steps` > 0, training then continues for exactly that many
steps at the final stage (no early stop; optionally with the learning rate decayed
linearly to 0), and the end-of-curriculum weights are kept as a snapshot. With `extra_steps` = 0 (default) nothing changes.
"""
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ThoughtModel
from task import make_batch


@dataclass
class Config:
    L: int = 2                 # layers
    kstar: int = 4             # curriculum goes up to K = kstar
    cond: str = "latent"       # "baseline" (T=0) or "latent" (T=k)
    seed: int = 0
    N: int = 10
    d: int = 64
    heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.0
    lr: float = 1e-3
    wd: float = 0.01
    clip: float = 1.0
    batch: int = 128
    advance_at: float = 0.95
    check_every: int = 250
    check_n: int = 500
    max_stage_steps: int = 5000
    max_steps: int = 20000
    extra_thoughts: int = 0    # robustness check only (T = k + extra); 0 in Phase 1
    cell_seeded: bool = False  # replication R1: init/data streams depend on (seed, L, k*), not seed alone
    extra_steps: int = 0       # R4: further training at the final stage after the curriculum ends (0 = R1-R3 rule)
    extra_lr_decay: bool = False  # R4: learning rate decays linearly to 0 over the extra steps
    extra_log_every: int = 0   # R4 pilot only: log accuracy at k* every this many extra steps (0 = off)
    extra_log_n: int = 2000

    def to_dict(self):
        return asdict(self)

    def eff_seed(self):
        """Seed actually used for init and all random streams. Phase 1: the seed
        itself, so runs with equal seed share init, data and curriculum prefix
        across k* (and across conditions). With cell_seeded, every (L, k*) cell
        gets its own streams; baseline and latent in the same cell stay paired."""
        if not self.cell_seeded:
            return self.seed
        return 1_000_003 * self.seed + 10_007 * self.L + 101 * self.kstar + 7


# Independent random streams per purpose, derived from the run seed.
STREAMS = {"train": 1, "check": 2, "eval": 3, "pairs": 4, "ablation": 5,
           "probe": 6, "attn": 7, "stage_eval": 8, "extra_check": 9}


def gen_for(seed, purpose):
    return torch.Generator().manual_seed(100_003 * seed + 7919 * STREAMS[purpose] + 17)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def n_thoughts(cfg, k):
    """T = 0 for baseline, T = k (+ extra_thoughts, robustness only) for latent."""
    return k + cfg.extra_thoughts if cfg.cond == "latent" else 0


def build_model(cfg):
    seed_everything(cfg.eff_seed())
    return ThoughtModel(cfg.N, cfg.d, cfg.L, cfg.heads, cfg.ff_mult, cfg.dropout)


@torch.no_grad()
def accuracy(model, cfg, k, n, gen, chunk=2000):
    was = model.training
    model.eval()
    correct = 0
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        prompt, hops = make_batch(m, k, cfg.N, gen)
        logits, _ = model(prompt, n_thoughts(cfg, k))
        correct += (logits.argmax(-1) == hops[:, -1]).sum().item()
    model.train(was)
    return correct / n


def train(cfg, log=print):
    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    g_train, g_check, g_stage = gen_for(cfg.eff_seed(), "train"), gen_for(cfg.eff_seed(), "check"), gen_for(cfg.eff_seed(), "stage_eval")
    curriculum_log, t0, step = [], time.time(), 0
    model.train()
    for kmax in range(1, cfg.kstar + 1):
        stage_steps, last_check = 0, None
        while True:
            _train_step(model, opt, cfg, kmax, g_train)
            step += 1
            stage_steps += 1
            if stage_steps % cfg.check_every == 0:
                last_check = accuracy(model, cfg, kmax, cfg.check_n, g_check)
                if (last_check >= cfg.advance_at or stage_steps >= cfg.max_stage_steps
                        or step >= cfg.max_steps):
                    break
        accs = {k: round(accuracy(model, cfg, k, 1000, g_stage), 4) for k in range(1, cfg.kstar + 1)}
        entry = {"stage_kmax": kmax, "steps": step, "stage_steps": stage_steps,
                 "mastered": bool(last_check is not None and last_check >= cfg.advance_at),
                 "last_check_acc": last_check, "acc": accs, "sec": round(time.time() - t0, 1)}
        curriculum_log.append(entry)
        log(f"  [{cfg.cond} L={cfg.L} k*={cfg.kstar} s{cfg.seed}] stage {kmax} done at step {step} "
            f"(mastered={entry['mastered']}): {accs} ({time.time() - t0:.0f}s)")
        if step >= cfg.max_steps:
            break
    info = {"curriculum_steps": step, "reached_final_stage": curriculum_log[-1]["stage_kmax"] == cfg.kstar,
            "curriculum_log": curriculum_log}
    if cfg.extra_steps > 0:
        # R4: keep the end-of-curriculum model (exactly what R1-R3 evaluated), then train on, with no early stop
        info["snapshot_state"] = {n: v.detach().clone() for n, v in model.state_dict().items()}
        info["wallclock_snapshot_s"] = round(time.time() - t0, 1)
        g_extra, extra_log = gen_for(cfg.eff_seed(), "extra_check"), []
        for i in range(1, cfg.extra_steps + 1):
            if cfg.extra_lr_decay:
                for group in opt.param_groups:
                    group["lr"] = cfg.lr * (cfg.extra_steps - i + 1) / cfg.extra_steps
            _train_step(model, opt, cfg, cfg.kstar, g_train)
            step += 1
            if cfg.extra_log_every and i % cfg.extra_log_every == 0:
                extra_log.append({"extra_step": i, "acc": accuracy(model, cfg, cfg.kstar, cfg.extra_log_n, g_extra)})
        info["extra_log"] = extra_log
    model.eval()
    info.update({"steps": step, "wallclock_train_s": round(time.time() - t0, 1)})
    return model, info


def _train_step(model, opt, cfg, kmax, g_train):
    k = int(torch.randint(1, kmax + 1, (), generator=g_train))
    prompt, hops = make_batch(cfg.batch, k, cfg.N, g_train)
    logits, _ = model(prompt, n_thoughts(cfg, k))
    loss = F.cross_entropy(logits, hops[:, -1])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
    opt.step()
