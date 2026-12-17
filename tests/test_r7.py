"""R7 code paths: training without the curriculum, ISR logging during the main phase, the mixed-route
phase (erased thoughts and start-node block on alternate steps), and the erased-thought check of a loaded
model. Every default must leave R1-R6 training bit for bit unchanged: the hashes below were recorded with
the R6 code, before any R7 change."""
import hashlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import ThoughtModel  # noqa: E402
from task import make_batch  # noqa: E402
import train as TR  # noqa: E402
from train import Config, train, gen_for, accuracy, forward_mode, step_mode, erase_patch, _acc_T  # noqa: E402

N = 10
X_POS = N + 1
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


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[n], sb[n]) for n in sa)


def model(L=2, seed=0):
    torch.manual_seed(seed)
    m = ThoughtModel(N, 32, L, 4)
    m.eval()
    return m


# Recorded with the R6 code (commit 7014f48) before the R7 changes, single-threaded.
R6_HASHES = [
    (dict(), "62210c85fa839c34", 40),
    (dict(extra_steps=10, extra_lr_decay=True), "9fcb2b811589a254", 50),
    (dict(cond="baseline", extra_steps=10, extra_lr_decay=True), "d799508251068f1f", 50),
    (dict(block_start=True, extra_steps=10, extra_lr_decay=True, stage_isr_pairs=50), "f6b6c027985796f4", 50),
]


@pytest.mark.parametrize("kw,h,steps", R6_HASHES)
def test_defaults_reproduce_r6_training_bit_for_bit(kw, h, steps):
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m, info = train(tiny(**kw), **QUIET)
    finally:
        torch.set_num_threads(n)
    assert digest(m) == h and info["steps"] == steps
    assert "main_isr_log" not in info and "mix_check" not in info


@torch.no_grad()
def test_forward_modes():
    m = model(L=2)
    prompt, _ = make_batch(16, 3, N, torch.Generator().manual_seed(1))
    plain, _ = m(prompt, 3)
    assert torch.equal(forward_mode(m, prompt, 3)[0], plain)
    assert torch.equal(forward_mode(m, prompt, 3, "open")[0], plain)
    zero, _ = m(prompt, 3, patch={j: torch.zeros(16, m.d) for j in (1, 2, 3)})
    assert torch.equal(forward_mode(m, prompt, 3, "erase")[0], zero)
    m.block_start = True
    blocked, _ = m(prompt, 3)
    m.block_start = False
    assert torch.equal(forward_mode(m, prompt, 3, "block")[0], blocked)
    assert m.block_start is False                       # the mode is switched back afterwards
    m.block_start = True
    assert torch.equal(forward_mode(m, prompt, 3, "erase")[0], zero)   # erase runs with the block off
    assert m.block_start is True
    with pytest.raises(ValueError):
        forward_mode(m, prompt, 3, "bogus")


@torch.no_grad()
def test_erased_thoughts_carry_nothing():
    """With every thought erased, the thought vectors cannot matter: the start node reaches the answer
    only directly. Two prompts differing only in their thought vectors give the same output."""
    m = model(L=3)
    prompt, _ = make_batch(16, 3, N, torch.Generator().manual_seed(2))
    a, _ = forward_mode(m, prompt, 3, "erase")
    rand = {j: torch.randn(16, m.d) for j in (1, 2, 3)}
    b, _ = m(prompt, 3, patch=rand)
    assert not torch.allclose(a, b)                      # thoughts matter normally
    assert torch.equal(a, m(prompt, 3, patch=erase_patch(3, 16, m.d))[0])
    pb = prompt.clone()
    pb[:, X_POS] = (prompt[:, X_POS] + 1) % N
    assert not torch.allclose(forward_mode(m, pb, 3, "erase")[0], a)   # and x is still read directly


def test_step_mode_alternates():
    assert [step_mode(tiny(), s) for s in (1, 2, 3)] == [None, None, None]
    assert [step_mode(tiny(mix_routes=True), s) for s in (1, 2, 3, 4)] == ["erase", "block", "erase", "block"]


def _record_k(monkeypatch):
    ks = []
    orig = TR.make_batch

    def rec(n, k, N, gen):
        if n == 16:                                      # training batches only (tiny batch size)
            ks.append(k)
        return orig(n, k, N, gen)
    monkeypatch.setattr(TR, "make_batch", rec)
    return ks


def test_no_curriculum_fixed_trains_only_at_kstar(monkeypatch):
    ks = _record_k(monkeypatch)
    _, info = train(tiny(kstar=3, no_curriculum="fixed", extra_steps=5, max_stage_steps=10, max_steps=30), **QUIET)
    assert set(ks) == {3} and len(ks) == 35
    log = info["curriculum_log"]
    assert len(log) == 1 and log[0]["stage_kmax"] == 3
    assert log[0]["stage_steps"] == 30                  # the single stage is capped by max_steps only


def test_no_curriculum_mix_samples_all_k_from_step_0(monkeypatch):
    ks = _record_k(monkeypatch)
    _, info = train(tiny(kstar=3, no_curriculum="mix", max_steps=60), **QUIET)
    assert len(info["curriculum_log"]) == 1 and set(ks[:30]) == {1, 2, 3}


def test_curriculum_flag_validated():
    with pytest.raises(ValueError):
        train(tiny(no_curriculum="sometimes"), **QUIET)
    with pytest.raises(ValueError):
        train(tiny(mix_routes=True, cond="baseline"), **QUIET)
    with pytest.raises(ValueError):
        train(tiny(mix_routes=True, block_start=True), **QUIET)


def test_isr_logging_does_not_change_training():
    m1, i1 = train(tiny(no_curriculum="fixed", extra_steps=5), **QUIET)
    m2, i2 = train(tiny(no_curriculum="fixed", extra_steps=5, isr_every=10, isr_every_pairs=40), **QUIET)
    assert same_state(m1, m2)
    log = i2["main_isr_log"]
    assert [e["step"] for e in log] == [10, 20, 30, 40]  # main phase only, not the extra steps
    assert all(set(e["isr"]) == {"1", "2"} and 0 <= e["acc"] <= 1 for e in log)
    m3, i3 = train(tiny(extra_steps=5, isr_every=10, isr_every_pairs=40), **QUIET)   # also with the curriculum
    m4, _ = train(tiny(extra_steps=5), **QUIET)
    assert same_state(m3, m4) and len(i3["main_isr_log"]) == 4


def test_mix_routes_uses_both_routes(monkeypatch):
    seen = []
    orig = TR.forward_mode

    def rec(model, prompt, T, mode=None):
        if model.training:
            seen.append(mode)
        return orig(model, prompt, T, mode)
    monkeypatch.setattr(TR, "forward_mode", rec)
    m, info = train(tiny(mix_routes=True, extra_steps=6), **QUIET)
    assert seen[:4] == ["erase", "block", "erase", "block"] and len(seen) == info["steps"]
    assert seen.count("erase") == seen.count("block")
    assert m.block_start is False
    assert set(info["mix_check"]) == {"erase", "block"}
    for mode in ("erase", "block"):                      # same 4,000 samples for both modes
        assert info["mix_check"][mode] == accuracy(m, tiny(), 2, 4000, gen_for(tiny().data_eff(), "mix_check"), mode=mode)
    e = info["curriculum_log"][-1]
    assert set(e["acc_erase"]) == set(e["acc_block"]) == {1, 2}
    m0, _ = train(tiny(extra_steps=6), **QUIET)
    assert not same_state(m, m0)


def test_mix_routes_check_needs_both_routes(monkeypatch):
    calls = []

    def fake_acc(model, cfg, k, n, gen, chunk=2000, mode=None):
        calls.append(mode)
        return {"erase": 1.0, "block": 0.5, None: 1.0}[mode]
    monkeypatch.setattr(TR, "accuracy", fake_acc)
    assert TR._check(None, tiny(mix_routes=True), 1, None) == 0.5
    assert calls == ["erase", "block"]
    assert TR._check(None, tiny(), 1, None) == 1.0


def test_erase_check_on_loaded_model(tmp_path):
    src, _ = train(tiny(), **QUIET)
    p = tmp_path / "m.pt"
    torch.save(src.state_dict(), p)
    _, info = train(tiny(warm_start=str(p), release_check=True, erase_check=True, max_steps=10, max_stage_steps=10), **QUIET)
    w = info["warm_start_acc"]
    assert set(w) == {"T0", "Tk", "Tk_blocked", "Tk_erased"}
    g = gen_for(tiny().data_eff(), "warm_eval")          # drawn last, after the R6 measurements
    _acc_T(src, 2, 0, 2000, g)
    _acc_T(src, 2, 2, 2000, g)
    src.block_start = True
    _acc_T(src, 2, 2, 2000, g)
    src.block_start = False
    assert _acc_T(src, 2, 2, 2000, g, mode="erase") == w["Tk_erased"]
    _, info0 = train(tiny(warm_start=str(p), release_check=True, max_steps=10, max_stage_steps=10), **QUIET)
    assert {k: info0["warm_start_acc"][k] for k in ("T0", "Tk", "Tk_blocked")} == {k: w[k] for k in ("T0", "Tk", "Tk_blocked")}
