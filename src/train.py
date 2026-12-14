"""Adaptive-curriculum training loop (same rule as the starter code).

Stage kmax = 1..K samples k ~ Uniform{1..kmax}. Every `check_every` steps the
accuracy at kmax is measured on `check_n` fresh samples; the stage ends when it
reaches `advance_at`, when the stage hits `max_stage_steps`, or when training
hits `max_steps`. Training ends after stage K (or at `max_steps`).

R4 only: with `extra_steps` > 0, training then continues for exactly that many
steps at the final stage (no early stop; optionally with the learning rate decayed
linearly to 0), and the end-of-curriculum weights are kept as a snapshot. With `extra_steps` = 0 (default) nothing changes.

R5 only (every default leaves R1-R4 behaviour bit-for-bit unchanged):
- `init_seed` / `data_seed` split the run seed: the model initialisation follows `init_seed`, while the
  training data, curriculum checks and all measurement streams follow `data_seed`. Unset, both equal `seed`.
- `warm_start`: path to a saved state dict that replaces the random initialisation.
- `stage_isr_pairs` > 0: at the end of every curriculum stage, also measure ISR at k = kmax (latent only).
- `extra_isr_every` > 0: during the extra steps, measure accuracy and ISR at k* every this many steps.
These measurements draw on their own random streams and never touch the training streams.

R6 only (defaults again leave everything unchanged):
- `block_start`: train and measure with the model's start-node block on (see model.py): positions after
  the prompt cannot see x, H_k or BOT, so x reaches the answer only through the thoughts.
- `release_check`: with `warm_start`, also record the loaded model's accuracy at k* with the block on,
  next to the existing unblocked measurement (descriptive; same warm_eval stream, drawn after it).
"""
import random
import time
from dataclasses import dataclass, asdict
from typing import Optional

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
    init_seed: Optional[int] = None   # R5: seed for the model initialisation only (None = seed)
    data_seed: Optional[int] = None   # R5: seed for data, curriculum checks and measurements (None = seed)
    warm_start: str = ""              # R5: start from this saved state dict instead of a random init
    stage_isr_pairs: int = 0          # R5: ISR at k = kmax at the end of every stage, on this many pairs (0 = off)
    extra_isr_every: int = 0          # R5: accuracy and ISR at k* every this many extra steps (0 = off)
    extra_isr_pairs: int = 1000
    block_start: bool = False         # R6: start node hidden from positions after the prompt
    release_check: bool = False       # R6: with warm_start, also measure the loaded model with the block on

    def to_dict(self):
        return asdict(self)

    def eff_seed(self):
        """Seed actually used for init and all random streams. Phase 1: the seed
        itself, so runs with equal seed share init, data and curriculum prefix
        across k* (and across conditions). With cell_seeded, every (L, k*) cell
        gets its own streams; baseline and latent in the same cell stay paired."""
        return self._eff(self.seed)

    def _eff(self, s):
        if not self.cell_seeded:
            return s
        return 1_000_003 * s + 10_007 * self.L + 101 * self.kstar + 7

    def init_eff(self):
        """R5: effective seed of the model initialisation (= eff_seed() unless init_seed is set)."""
        return self._eff(self.seed if self.init_seed is None else self.init_seed)

    def data_eff(self):
        """R5: effective seed of data, curriculum and measurement streams (= eff_seed() unless data_seed is set)."""
        return self._eff(self.seed if self.data_seed is None else self.data_seed)


# Independent random streams per purpose, derived from the run seed.
STREAMS = {"train": 1, "check": 2, "eval": 3, "pairs": 4, "ablation": 5,
           "probe": 6, "attn": 7, "stage_eval": 8, "extra_check": 9,
           "stage_isr": 10, "extra_isr": 11, "cross": 12, "warm_eval": 13}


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
    seed_everything(cfg.init_eff())
    m = ThoughtModel(cfg.N, cfg.d, cfg.L, cfg.heads, cfg.ff_mult, cfg.dropout)
    m.block_start = cfg.block_start
    return m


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


@torch.no_grad()
def _isr_all(model, cfg, k, n_pairs, purpose):
    """R5 logging: ISR_j at hop count k for every thought j, on a fresh stream of its own (same pairs
    every time it is called with the same purpose and k). Never touches the training streams."""
    import metrics   # local import: metrics imports this module
    g = gen_for(cfg.data_eff(), purpose)
    out = {}
    for j in range(1, n_thoughts(cfg, k) + 1):
        r = metrics.isr(model, cfg, k, j, n_pairs, g)
        out[str(j)] = {"isr": r["isr"], "outcomes": r["outcomes"]}
    return out


@torch.no_grad()
def _acc_T(model, k, T, n, gen, N=10):
    prompt, hops = make_batch(n, k, N, gen)
    logits, _ = model(prompt, T)
    return (logits.argmax(-1) == hops[:, -1]).float().mean().item()


def train(cfg, log=print):
    model = build_model(cfg)
    info = {}
    if cfg.warm_start:
        model.load_state_dict(torch.load(cfg.warm_start))
        # descriptive only: how the loaded model does at k* before any training, without and with thoughts
        g = gen_for(cfg.data_eff(), "warm_eval")
        info["warm_start_acc"] = {"T0": _acc_T(model, cfg.kstar, 0, 2000, g, cfg.N),
                                  "Tk": _acc_T(model, cfg.kstar, n_thoughts(cfg, cfg.kstar), 2000, g, cfg.N)}
        if cfg.release_check:     # R6: the same model with the start-node block switched on
            was, model.block_start = model.block_start, True
            info["warm_start_acc"]["Tk_blocked"] = _acc_T(model, cfg.kstar, n_thoughts(cfg, cfg.kstar), 2000, g, cfg.N)
            model.block_start = was
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    g_train, g_check, g_stage = gen_for(cfg.data_eff(), "train"), gen_for(cfg.data_eff(), "check"), gen_for(cfg.data_eff(), "stage_eval")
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
        if cfg.stage_isr_pairs and cfg.cond == "latent":
            entry["isr"] = _isr_all(model, cfg, kmax, cfg.stage_isr_pairs, "stage_isr")
        curriculum_log.append(entry)
        log(f"  [{cfg.cond} L={cfg.L} k*={cfg.kstar} s{cfg.seed}] stage {kmax} done at step {step} "
            f"(mastered={entry['mastered']}): {accs} ({time.time() - t0:.0f}s)")
        if step >= cfg.max_steps:
            break
    info.update({"curriculum_steps": step, "reached_final_stage": curriculum_log[-1]["stage_kmax"] == cfg.kstar,
                 "curriculum_log": curriculum_log})
    if cfg.extra_steps > 0:
        # R4: keep the end-of-curriculum model (exactly what R1-R3 evaluated), then train on, with no early stop
        info["snapshot_state"] = {n: v.detach().clone() for n, v in model.state_dict().items()}
        info["wallclock_snapshot_s"] = round(time.time() - t0, 1)
        g_extra, extra_log, extra_isr_log = gen_for(cfg.data_eff(), "extra_check"), [], []
        for i in range(1, cfg.extra_steps + 1):
            if cfg.extra_lr_decay:
                for group in opt.param_groups:
                    group["lr"] = cfg.lr * (cfg.extra_steps - i + 1) / cfg.extra_steps
            _train_step(model, opt, cfg, cfg.kstar, g_train)
            step += 1
            if cfg.extra_log_every and i % cfg.extra_log_every == 0:
                extra_log.append({"extra_step": i, "acc": accuracy(model, cfg, cfg.kstar, cfg.extra_log_n, g_extra)})
            if cfg.extra_isr_every and i % cfg.extra_isr_every == 0:
                e = {"extra_step": i, "acc": accuracy(model, cfg, cfg.kstar, 2000, gen_for(cfg.data_eff(), "extra_isr"))}
                if cfg.cond == "latent":
                    e["isr"] = _isr_all(model, cfg, cfg.kstar, cfg.extra_isr_pairs, "extra_isr")
                extra_isr_log.append(e)
        info["extra_log"] = extra_log
        if cfg.extra_isr_every:
            info["extra_isr_log"] = extra_isr_log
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
