"""R6 code paths: the start-node block must hide x (and the prompt tokens after it) from every position
after the prompt, must be off by default and never saved with the weights, and must leave training
unchanged when off."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import ThoughtModel  # noqa: E402
from task import make_batch  # noqa: E402
from train import Config, build_model, train, gen_for  # noqa: E402
import metrics  # noqa: E402

N = 10
X_POS = N + 1          # start node; H_k at N+2, BOT at N+3, first thought at N+4


def tiny(**kw):
    base = dict(L=1, kstar=2, cond="latent", seed=3, d=16, heads=2, check_every=10, check_n=50,
                max_stage_steps=20, max_steps=40, batch=16, cell_seeded=True)
    base.update(kw)
    return Config(**base)


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[n], sb[n]) for n in sa)


def model(L=2, seed=0):
    torch.manual_seed(seed)
    m = ThoughtModel(N, 32, L, 4)
    m.eval()
    return m


def pair_same_f(k, n=16, seed=1):
    """Prompts A and B with the same function and different start nodes."""
    pa, _ = make_batch(n, k, N, torch.Generator().manual_seed(seed))
    pb = pa.clone()
    pb[:, X_POS] = (pa[:, X_POS] + 1) % N
    return pa, pb


def test_block_off_by_default_and_not_saved(tmp_path):
    m = model()
    assert m.block_start is False
    assert build_model(tiny()).block_start is False and build_model(tiny(block_start=True)).block_start is True
    m.block_start = True
    p = tmp_path / "m.pt"
    torch.save(m.state_dict(), p)
    fresh = model(seed=5)
    fresh.load_state_dict(torch.load(p))
    assert fresh.block_start is False and same_state(fresh, m)


@torch.no_grad()
def test_block_cached_equals_recompute():
    m = model(L=3)
    m.block_start = True
    pa, _ = pair_same_f(3)
    a, ta = m(pa, 3)
    b, tb = m(pa, 3, recompute=True)
    assert torch.allclose(a, b, atol=1e-5)
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ta, tb))


@torch.no_grad()
def test_block_start_node_reaches_answer_only_through_thoughts():
    m = model(L=3)
    for k in (2, 3):
        pa, pb = pair_same_f(k)
        m.block_start = True
        lb, tb = m(pb, k)
        la_patched, _ = m(pa, k, patch={1: tb[0]})
        assert torch.equal(la_patched, lb)              # thought 1 carries everything about x
        la, _ = m(pa, k)
        assert not torch.allclose(la, lb)               # and x does matter
        m.block_start = False                           # without the block, x is also read directly
        lb0, tb0 = m(pb, k)
        la0_patched, _ = m(pa, k, patch={1: tb0[0]})
        assert not torch.allclose(la0_patched, lb0)


@torch.no_grad()
def test_block_attention_weights():
    m = model(L=2)
    m.block_start = True
    pa, _ = pair_same_f(3)
    _, _, attn, _, logits2 = m.forward_with_attn(pa, 3)
    P = m.lay.PROMPT_LEN
    for w in attn:                                      # (B, H, S, S)
        assert torch.all(w[:, :, P:, X_POS:P] == 0)     # x, H_k, BOT hidden from every later position
        assert torch.all(w[:, :, P:, :X_POS].sum(-1) > 0)   # the function listing and Q stay visible
        assert torch.all(w[:, :, :P, :P].triu(1) == 0)  # prompt rows: plain causal attention
    a, _ = m(pa, 3)
    assert torch.allclose(a, logits2, atol=1e-5)


@torch.no_grad()
def test_toggling_block_is_exact():
    m = model(L=2)
    pa, _ = pair_same_f(2)
    a0, _ = m(pa, 2)
    m.block_start = True
    a1, _ = m(pa, 2)
    m.block_start = False
    a2, _ = m(pa, 2)
    assert torch.equal(a0, a2) and not torch.allclose(a0, a1)


def test_identity_patch_exact_with_block():
    m = model(L=2)
    m.block_start = True
    r = metrics.identity_patch_check(m, tiny(d=32, L=2), 2, 64, gen_for(1, "ablation"))
    assert r["bitwise_equal"]


def test_training_unchanged_when_off_and_changed_when_on():
    m1, _ = train(tiny(extra_steps=10, extra_lr_decay=True), log=lambda *a: None)
    m2, _ = train(tiny(extra_steps=10, extra_lr_decay=True, block_start=False, release_check=False),
                  log=lambda *a: None)
    m3, _ = train(tiny(extra_steps=10, extra_lr_decay=True, block_start=True), log=lambda *a: None)
    assert same_state(m1, m2) and not same_state(m1, m3)
    assert m3.block_start is True and m1.block_start is False


def test_release_from_forced_model(tmp_path):
    forced, _ = train(tiny(block_start=True), log=lambda *a: None)
    p = tmp_path / "forced.pt"
    torch.save(forced.state_dict(), p)
    released, info = train(tiny(warm_start=str(p), release_check=True, max_steps=10, max_stage_steps=10),
                           log=lambda *a: None)
    assert released.block_start is False
    assert set(info["warm_start_acc"]) == {"T0", "Tk", "Tk_blocked"}
    # the blocked accuracy of the loaded model equals that of the forced model itself on the same samples
    g = gen_for(tiny().data_eff(), "warm_eval")
    from train import _acc_T
    _acc_T(forced, 2, 0, 2000, g)
    _acc_T(forced, 2, 2, 2000, g)
    assert _acc_T(forced, 2, 2, 2000, g) == info["warm_start_acc"]["Tk_blocked"]
    _, info2 = train(tiny(warm_start=str(p), max_steps=10, max_stage_steps=10), log=lambda *a: None)
    assert info2["warm_start_acc"]["T0"] == info["warm_start_acc"]["T0"]
    assert info2["warm_start_acc"]["Tk"] == info["warm_start_acc"]["Tk"]
