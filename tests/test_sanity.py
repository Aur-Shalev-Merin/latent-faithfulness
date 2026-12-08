"""Sanity tests from spec section 4.5 (plus a few plumbing checks).

Run: python -m pytest tests/test_sanity.py -v
The reproduction test trains two L=2, k*=4 models (a few minutes on CPU).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from task import Layout, make_batch, make_pair_batch, iterate, chance  # noqa: E402
from model import ThoughtModel  # noqa: E402
from train import Config, train, accuracy, gen_for, build_model  # noqa: E402
import metrics  # noqa: E402

torch.set_num_threads(1)


# ---------------------------------------------------------------- task
def test_task_hops_and_layout():
    lay = Layout(10)
    assert (lay.Q, lay.BOT, lay.EOT, lay.VOCAB, lay.MAXLEN, lay.X_POS) == (10, 17, 18, 19, 21, 11)
    g = torch.Generator().manual_seed(0)
    for k in range(1, 7):
        prompt, hops = make_batch(256, k, 10, g)
        assert prompt.shape == (256, 14) and hops.shape == (256, k + 1)
        for b in range(0, 256, 37):
            f = prompt[b, :10].tolist()
            v = prompt[b, lay.X_POS].item()
            assert hops[b, 0].item() == v
            for j in range(1, k + 1):
                v = f[v]
                assert hops[b, j].item() == v
            assert prompt[b, 12].item() == lay.hop_token(k) and prompt[b, 13].item() == lay.BOT


def test_chance_is_well_above_uniform():
    g = torch.Generator().manual_seed(0)
    for k in range(1, 7):
        c = chance(k, 10, n_funcs=20000, gen=g)
        assert 0.2 < c < 0.6, (k, c)


# ---------------------------------------------------------------- pair filter
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_pair_filter(k):
    g = torch.Generator().manual_seed(k)
    lay = Layout(10)
    for j in range(1, k + 1):
        pA, pB, hA, hB, rate = make_pair_batch(2000, k, j, 10, g)
        assert pA.shape == pB.shape == (2000, 14)
        assert 0 < rate <= 1
        # same function and hop token, different start node
        same = torch.ones(14, dtype=torch.bool); same[lay.X_POS] = False
        assert torch.equal(pA[:, same], pB[:, same])
        assert (pA[:, lay.X_POS] != pB[:, lay.X_POS]).all()
        # both inequality constraints
        assert (hA[:, k] != hB[:, k]).all()
        assert (hA[:, j] != hB[:, j]).all()
        # hops are consistent with the prompts
        assert torch.equal(hA, iterate(pA[:, :10], pA[:, lay.X_POS], k))
        assert torch.equal(hB, iterate(pB[:, :10], pB[:, lay.X_POS], k))


# ---------------------------------------------------------------- patching
def _model(L=2, seed=0):
    torch.manual_seed(seed)
    return ThoughtModel(10, 64, L, 4).eval()


@pytest.mark.parametrize("L", [1, 2, 4])
def test_identity_patch_random_init(L):
    m = _model(L)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for k in (1, 3, 6):
            prompt, _ = make_batch(300, k, 10, g)
            logits, th = m(prompt, k)
            for j in range(1, k + 1):
                lp, thp = m(prompt, k, patch={j: th[j - 1].clone()})
                assert (lp - logits).abs().max().item() <= 1e-6
                assert torch.equal(lp, logits)              # in fact bitwise
                for a, b in zip(th, thp):
                    assert torch.equal(a, b)


def test_patch_only_affects_later_thoughts():
    m = _model(2)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        prompt, _ = make_batch(64, 4, 10, g)
        _, th = m(prompt, 4)
        repl = torch.randn(64, 64, generator=g)
        _, thp = m(prompt, 4, patch={2: repl})
        assert torch.equal(thp[0], th[0])                   # before j: unchanged
        assert torch.equal(thp[1], repl)                    # returned thought = replacement
        assert not torch.allclose(thp[2], th[2])            # after j: recomputed from patch
    with pytest.raises(ValueError):
        m(prompt, 4, patch={5: repl})


def test_instrumented_forward_matches():
    m = _model(3)
    g = torch.Generator().manual_seed(3)
    prompt, _ = make_batch(200, 4, 10, g)
    logits, _, attn, _, logits2 = m.forward_with_attn(prompt, 4)
    assert (logits - logits2).abs().max().item() < 1e-5
    assert len(attn) == 3 and attn[0].shape == (200, 4, 14 + 4 + 1, 14 + 4 + 1)
    s = attn[0].sum(-1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)
    assert attn[0][..., 0, 1:].abs().max().item() == 0.0     # causal


def test_trained_model_identity_patch():
    """Identity patch on a (briefly) trained latent model via the metrics helper."""
    cfg = Config(L=2, kstar=2, cond="latent", seed=0, max_steps=250, max_stage_steps=250)
    model, _ = train(cfg, log=lambda *a: None)
    r = metrics.identity_patch_check(model, cfg, 2, 500, gen_for(0, "ablation"))
    assert r["maxdiff"] <= 1e-6


# ---------------------------------------------------------------- determinism
def test_determinism():
    accs = []
    for _ in range(2):
        cfg = Config(L=2, kstar=2, cond="latent", seed=0, max_steps=1500)
        model, info = train(cfg, log=lambda *a: None)
        accs.append((accuracy(model, cfg, 2, 4000, gen_for(0, "eval")), info["steps"]))
    assert abs(accs[0][0] - accs[1][0]) <= 0.005, accs
    assert accs[0][1] == accs[1][1]


def test_init_identical_across_conditions():
    a = build_model(Config(L=2, cond="baseline", seed=1))
    b = build_model(Config(L=2, cond="latent", seed=1, kstar=6))
    for (n1, p1), (n2, p2) in zip(a.state_dict().items(), b.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2)


# ---------------------------------------------------------------- reproduction
@pytest.mark.slow
def test_reproduction_L2_k4():
    """L=2, k*=4: latent ~100% and baseline < 95% (starter result: 100% vs 75%)."""
    out = {}
    for cond in ("baseline", "latent"):
        cfg = Config(L=2, kstar=4, cond=cond, seed=0)
        model, info = train(cfg, log=print)
        out[cond] = accuracy(model, cfg, 4, 4000, gen_for(0, "eval"))
        print(cond, out[cond], info["steps"])
    assert out["latent"] >= 0.95, out
    assert out["baseline"] < 0.95, out


# ---------------------------------------------------------------- cache == full recompute
@pytest.mark.parametrize("L", [1, 2, 6])
def test_cached_forward_equals_full_recompute(L):
    m = _model(L, seed=3)
    g = torch.Generator().manual_seed(4)
    for k in (0, 1, 4, 6):
        prompt, hops = make_batch(64, max(k, 1), 10, g)
        with torch.no_grad():
            l1, t1 = m(prompt, k)
            l2, t2 = m(prompt, k, recompute=True)
        assert (l1 - l2).abs().max().item() < 1e-5
        for a, b in zip(t1, t2):
            assert (a - b).abs().max().item() < 1e-5
        if k:   # patched runs agree too
            repl = torch.randn(64, 64, generator=g)
            with torch.no_grad():
                l1, _ = m(prompt, k, patch={1: repl})
                l2, _ = m(prompt, k, patch={1: repl}, recompute=True)
            assert (l1 - l2).abs().max().item() < 1e-5
    # gradients agree
    m.train()
    prompt, hops = make_batch(64, 4, 10, g)
    grads = []
    for rec in (False, True):
        m.zero_grad()
        torch.nn.functional.cross_entropy(m(prompt, 4, recompute=rec)[0], hops[:, -1]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert (grads[0] - grads[1]).abs().max().item() < 1e-5 * max(1.0, grads[1].abs().max().item())


# ---------------------------------------------------------------- replication R1: per-cell seeding
def test_phase1_seeding_unchanged():
    for s in (0, 1, 2):
        assert Config(seed=s, L=4, kstar=3).eff_seed() == s


def test_cell_seeding_independent_across_cells_paired_across_conditions():
    base = dict(seed=100, cell_seeded=True)
    seeds = {(L, k): Config(L=L, kstar=k, **base).eff_seed() for L in (2, 3, 4, 6) for k in range(1, 7)}
    assert len(set(seeds.values())) == len(seeds)                       # every cell distinct
    others = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
              for s in (101, 102, 103, 104, 105) for L in (2, 3, 4, 6) for k in range(1, 7)}
    assert not (set(seeds.values()) & others)                           # distinct across replicate seeds
    assert not ({0, 1, 2, 7} & (set(seeds.values()) | others))          # disjoint from Phase 1 / trial seeds
    a = build_model(Config(L=2, kstar=3, cond="baseline", **base))
    b = build_model(Config(L=2, kstar=3, cond="latent", **base))
    c = build_model(Config(L=2, kstar=4, cond="latent", **base))
    pa, pb, pc = (torch.cat([p.flatten() for p in m.parameters()]) for m in (a, b, c))
    assert torch.equal(pa, pb)          # baseline/latent paired within a cell
    assert not torch.equal(pb, pc)      # different k* -> different init


# ---------------------------------------------------------------- round R2: new seeds and L = 5
def test_r2_seeds_distinct_from_all_earlier_runs():
    r2 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(200, 206) for L in (2, 3, 4, 5, 6) for k in range(1, 7)}
    r1 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(100, 106) for L in (2, 3, 4, 6) for k in range(1, 7)}
    assert len(r2) == 6 * 5 * 6
    assert not (r2 & r1) and not (r2 & {0, 1, 2, 7})
    assert max(r2) < 2 ** 32                                         # numpy seed range
    m = build_model(Config(L=5, kstar=3, cond="latent", seed=200, cell_seeded=True))
    assert len(m.body.layers) == 5


def test_r3_seeds_distinct_from_all_earlier_runs():
    cells = [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3), (6, 1), (6, 2), (6, 3), (6, 4)]
    r3 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed() for s in range(300, 320) for L, k in cells}
    r2 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(200, 206) for L in (2, 3, 4, 5, 6) for k in range(1, 7)}
    r1 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(100, 106) for L in (2, 3, 4, 6) for k in range(1, 7)}
    assert len(r3) == 20 * len(cells)
    assert not (r3 & r2) and not (r3 & r1) and not (r3 & {0, 1, 2, 7})
    assert max(r3) < 2 ** 32


def test_r4_seeds_distinct_from_all_earlier_runs():
    cells = [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3), (5, 4), (6, 2), (6, 3), (6, 4)]
    r4 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed() for s in range(400, 420) for L, k in cells}
    r3_cells = [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3), (6, 1), (6, 2), (6, 3), (6, 4)]
    r3 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed() for s in range(300, 320) for L, k in r3_cells}
    r2 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(200, 206) for L in (2, 3, 4, 5, 6) for k in range(1, 7)}
    r1 = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
          for s in range(100, 106) for L in (2, 3, 4, 6) for k in range(1, 7)}
    pilot = {Config(L=L, kstar=k, seed=s, cell_seeded=True).eff_seed()
             for s in (900, 901, 902) for L, k in [(2, 2), (3, 3), (4, 4), (5, 4)]}
    assert len(r4) == 20 * len(cells)
    assert not (r4 & r3) and not (r4 & r2) and not (r4 & r1) and not (r4 & pilot) and not (r4 & {0, 1, 2, 7})
    assert max(r4) < 2 ** 32


def test_extra_steps_zero_is_unchanged_and_decay_reaches_zero():
    from train import train
    base = Config(L=2, kstar=1, cond="latent", seed=5, check_every=50, max_steps=100)
    m0, i0 = train(base, log=lambda *_: None)
    m1, i1 = train(Config(**{**base.to_dict(), "extra_steps": 0}), log=lambda *_: None)
    assert i0["steps"] == i1["steps"] and "snapshot_state" not in i0
    assert all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), m1.state_dict().values()))
    m2, i2 = train(Config(**{**base.to_dict(), "extra_steps": 20, "extra_lr_decay": True}), log=lambda *_: None)
    assert i2["steps"] == i2["curriculum_steps"] + 20 and i2["curriculum_steps"] == i0["steps"]
    assert all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), i2["snapshot_state"].values()))
