"""R10 code paths: Coconut's curriculum (written reasoning steps replaced by thoughts, stage by stage).
Every default must leave R1-R9 training bit for bit unchanged: the hashes below were recorded with the R9
code (commit 46a4bce), before any R10 change."""
import hashlib
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import ThoughtModel  # noqa: E402
from task import make_batch, iterate  # noqa: E402
import metrics  # noqa: E402
import train as TR  # noqa: E402
from train import (Config, train, gen_for, coconut_targets, coconut_accuracy, coconut_isr,  # noqa: E402
                   _train_step, _train_step_coconut, build_model)

N = 10
QUIET = dict(log=lambda *a: None)


def tiny(**kw):
    base = dict(L=1, kstar=2, cond="latent", seed=3, d=16, heads=2, check_every=10, check_n=50,
                max_stage_steps=20, max_steps=40, batch=16, cell_seeded=True)
    base.update(kw)
    return Config(**base)


def digest(m):
    s = hashlib.sha256()
    for n, v in sorted(m.state_dict().items()):
        s.update(n.encode())
        s.update(v.detach().numpy().tobytes())
    return s.hexdigest()[:16]


def model(L=2, seed=0, d=32):
    torch.manual_seed(seed)
    m = ThoughtModel(N, d, L, 4)
    m.eval()
    return m


R9_HASHES = [
    (dict(), "62210c85fa839c34", 40),
    (dict(extra_steps=10, extra_lr_decay=True), "9fcb2b811589a254", 50),
    (dict(no_curriculum="fixed", extra_steps=10, extra_lr_decay=True, isr_every=10, isr_every_pairs=20),
     "5aaa7affb70bab8c", 50),
    (dict(no_curriculum="mix", extra_steps=10, extra_lr_decay=True), "410e0a77e2ba60e1", 50),
    (dict(mix_routes=True, extra_steps=10, extra_lr_decay=True), "b8397a17919108a0", 50),
    (dict(kstar=3, cond="baseline", extra_steps=10, extra_lr_decay=True), "ce9c31c3ef9aa379", 50),
]


@pytest.mark.parametrize("kw,h,steps", R9_HASHES)
def test_defaults_reproduce_r9_training_bit_for_bit(kw, h, steps):
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m, info = train(tiny(**kw), **QUIET)
    finally:
        torch.set_num_threads(n)
    assert digest(m) == h and info["steps"] == steps


@torch.no_grad()
@pytest.mark.parametrize("L,k", [(1, 2), (2, 3), (3, 4)])
def test_final_stage_equals_standard_forward(L, k):
    m = model(L=L)
    prompt, _ = make_batch(32, k, N, torch.Generator().manual_seed(1))
    std, th = m(prompt, k)
    co, th2 = m.forward_coconut(prompt, k, prompt[:, :0])
    gen, W, th3 = m.generate_coconut(prompt, k, k)
    assert co.shape == (32, 1, N) and W.shape == (32, 0)
    assert torch.equal(co[:, 0], std) and torch.equal(gen, std)
    assert all(torch.equal(a, b) for a, b in zip(th, th2)) and all(torch.equal(a, b) for a, b in zip(th, th3))


@torch.no_grad()
@pytest.mark.parametrize("s", [0, 1, 2, 3])
def test_teacher_forced_equals_full_recompute(s):
    k = 4
    m = model(L=2)
    prompt, hops = make_batch(16, k, N, torch.Generator().manual_seed(2))
    written, _ = coconut_targets(hops, s, k)
    logits, thoughts = m.forward_coconut(prompt, s, written)
    emb = m.tok(prompt)                        # full recompute: rebuild every thought from scratch
    th = []
    for j in range(s):
        h = m.run(emb)[:, -1]
        th.append(h)
        emb = torch.cat([emb, h[:, None]], 1)
    emb = torch.cat([emb, m.tok(torch.cat([torch.full_like(prompt[:, :1], m.lay.EOT), written], 1))], 1)
    ref = m.head(m.run(emb)[:, -(k - s + 1):])
    assert logits.shape == ref.shape == (16, k - s + 1, N)
    assert torch.allclose(logits, ref, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(thoughts, th))


@torch.no_grad()
@pytest.mark.parametrize("s", [0, 1, 2])
def test_generation_matches_teacher_forcing_on_its_own_tokens(s):
    k = 3
    m = model(L=2, seed=4)
    prompt, _ = make_batch(16, k, N, torch.Generator().manual_seed(3))
    ans, W, _ = m.generate_coconut(prompt, s, k)
    assert W.shape == (16, k - s)
    tf, _ = m.forward_coconut(prompt, s, W)
    assert torch.allclose(tf[:, -1], ans, atol=1e-5)
    assert torch.equal(tf[:, :-1].argmax(-1), W)          # each written token is the argmax before it


def test_targets():
    f = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 0]])
    hops = iterate(f, torch.tensor([0]), 4)                # 0 -> 1 -> 2 -> 3 -> 4
    w, t = coconut_targets(hops, 0, 4)
    assert w.tolist() == [[1, 2, 3, 4]] and t.tolist() == [[1, 2, 3, 4, 4]]
    w, t = coconut_targets(hops, 3, 4)
    assert w.tolist() == [[4]] and t.tolist() == [[4, 4]]
    w, t = coconut_targets(hops, 4, 4)
    assert w.shape == (1, 0) and t.tolist() == [[4]]


@torch.no_grad()
def test_identity_patch_and_isr_at_final_stage_match_standard():
    k = 3
    m = model(L=2, seed=5)
    prompt, _ = make_batch(16, k, N, torch.Generator().manual_seed(4))
    for s in (1, 2, 3):
        ans, W, th = m.generate_coconut(prompt, s, k)
        for j in range(1, s + 1):
            ans2, W2, _ = m.generate_coconut(prompt, s, k, patch={j: th[j - 1]})
            assert torch.equal(ans, ans2) and torch.equal(W, W2)
    cfg = Config(L=2, kstar=k, cond="latent", d=32)
    for j in (1, 2, 3):
        a = coconut_isr(m, cfg, k, j, 300, torch.Generator().manual_seed(9))
        b = metrics.isr(m, cfg, k, j, 300, torch.Generator().manual_seed(9))
        assert a["isr"] == b["isr"] and a["outcomes"] == b["outcomes"]


def test_final_stage_training_step_equals_fixed_k_step():
    cfg = tiny(kstar=3, d=32, heads=4, L=2)
    a, b = build_model(cfg), build_model(cfg)
    oa = torch.optim.AdamW(a.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    ob = torch.optim.AdamW(b.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    ga, gb = gen_for(1, "train"), gen_for(1, "train")
    for _ in range(3):
        _train_step_coconut(a, oa, cfg, 3, ga)
        _train_step(b, ob, Config(**{**cfg.to_dict(), "no_curriculum": "fixed"}), 3, gb)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.allclose(sa[n], sb[n], atol=1e-6) for n in sa)


def test_coconut_training_runs_every_stage_in_order(monkeypatch):
    seen = []
    real = TR._train_step_coconut

    def rec(model, opt, cfg, s, g):
        seen.append(s)
        return real(model, opt, cfg, s, g)
    monkeypatch.setattr(TR, "_train_step_coconut", rec)
    cfg = tiny(kstar=2, coconut=True, max_stage_steps=20, max_steps=200, extra_steps=10, extra_lr_decay=True,
               stage_isr_pairs=20)
    m, info = train(cfg, **QUIET)
    stages = [e["coconut_stage"] for e in info["curriculum_log"]]
    assert stages == [0, 1, 2] and info["reached_final_stage"]
    assert seen == sorted(seen) and seen[0] == 0 and seen[-10:] == [2] * 10
    assert info["steps"] == len(seen)
    assert "isr" not in info["curriculum_log"][0]
    assert sorted(info["curriculum_log"][1]["isr"]) == ["1"] and sorted(info["curriculum_log"][2]["isr"]) == ["1", "2"]
    m2, info2 = train(cfg, **QUIET)                    # deterministic
    assert digest(m) == digest(m2)


def test_coconut_flag_validated():
    for kw in (dict(cond="baseline"), dict(block_start=True), dict(mix_routes=True), dict(no_curriculum="fixed"),
               dict(isr_every=10)):
        with pytest.raises(ValueError):
            train(tiny(coconut=True, **kw), **QUIET)


def test_coconut_warm_start_from_no_thought_model(tmp_path):
    base, _ = train(tiny(cond="baseline", kstar=2, extra_steps=5), **QUIET)
    path = str(tmp_path / "b.pt")
    torch.save(base.state_dict(), path)
    m, info = train(tiny(kstar=2, coconut=True, warm_start=path, max_steps=60), **QUIET)
    assert set(info["warm_start_acc"]) == {"T0", "Tk"} and info["steps"] > 0
