"""R5 code paths: the seed split, warm start and the new logging must leave R1-R4 training unchanged,
and the cross-function interchange must read out what a thought holds."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from train import Config, build_model, train, gen_for, STREAMS  # noqa: E402
from task import make_cross_pair_batch, cross_candidates, iterate, build_prompt  # noqa: E402
import metrics  # noqa: E402


def tiny(**kw):
    base = dict(L=1, kstar=2, cond="latent", seed=3, d=16, heads=2, check_every=10, check_n=50,
                max_stage_steps=20, max_steps=40, batch=16, cell_seeded=True)
    base.update(kw)
    return Config(**base)


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[n], sb[n]) for n in sa)


def test_streams_distinct():
    assert len(set(STREAMS.values())) == len(STREAMS)


def test_default_seeds_unchanged():
    for cs in (False, True):
        c = tiny(cell_seeded=cs)
        assert c.init_eff() == c.data_eff() == c.eff_seed()
        assert tiny(cell_seeded=cs, init_seed=3).init_eff() == c.eff_seed()


def test_explicit_init_seed_equal_to_seed_is_identical():
    m1, _ = train(tiny(extra_steps=10, extra_lr_decay=True), log=lambda *a: None)
    m2, _ = train(tiny(extra_steps=10, extra_lr_decay=True, init_seed=3), log=lambda *a: None)
    assert same_state(m1, m2)


def test_logging_does_not_change_training():
    m1, i1 = train(tiny(extra_steps=12), log=lambda *a: None)
    m2, i2 = train(tiny(extra_steps=12, stage_isr_pairs=40, extra_isr_every=4, extra_isr_pairs=40),
                   log=lambda *a: None)
    assert same_state(m1, m2)
    assert i1["curriculum_log"][0]["steps"] == i2["curriculum_log"][0]["steps"]
    assert all("isr" in e for e in i2["curriculum_log"])
    assert set(i2["curriculum_log"][1]["isr"]) == {"1", "2"}         # stage kmax=2: thoughts 1..2 at k=2
    assert [e["extra_step"] for e in i2["extra_isr_log"]] == [4, 8, 12]
    assert "isr" not in i1["curriculum_log"][0] and "extra_isr_log" not in i1


def test_baseline_has_no_isr_logging():
    _, info = train(tiny(cond="baseline", stage_isr_pairs=40), log=lambda *a: None)
    assert all("isr" not in e for e in info["curriculum_log"])


def test_init_seed_changes_init_only():
    c1, c2 = tiny(), tiny(init_seed=4)
    assert not same_state(build_model(c1), build_model(c2))
    assert c1.data_eff() == c2.data_eff()                              # same data and curriculum streams
    g1, g2 = gen_for(c1.data_eff(), "train"), gen_for(c2.data_eff(), "train")
    assert torch.equal(torch.randint(0, 10, (50,), generator=g1), torch.randint(0, 10, (50,), generator=g2))


def test_warm_start_loads_weights(tmp_path):
    src, _ = train(tiny(cond="baseline"), log=lambda *a: None)
    p = tmp_path / "w.pt"
    torch.save(src.state_dict(), p)
    cfg = tiny(warm_start=str(p), max_steps=10, max_stage_steps=10)
    m = build_model(cfg)
    m.load_state_dict(torch.load(p))
    assert same_state(m, src)
    _, info = train(cfg, log=lambda *a: None)
    assert set(info["warm_start_acc"]) == {"T0", "Tk"}


def test_cross_candidates_bruteforce():
    g = torch.Generator().manual_seed(0)
    for k in (2, 3, 4):
        pA, pB, cand, a, rate = make_cross_pair_batch(200, k, 10, g)
        assert 0 < rate < 1 and cand.shape == (200, k + 1)
        for i in range(0, 200, 37):
            fa, xa = pA[i, :10].tolist(), int(pA[i, 11])
            fb, xb = pB[i, :10].tolist(), int(pB[i, 11])
            for m in range(k + 1):
                v = xb
                for _ in range(m):
                    v = fb[v]
                for _ in range(k - m):
                    v = fa[v]
                assert v == int(cand[i, m])
            v = xa
            for _ in range(k):
                v = fa[v]
            assert v == int(a[i])
            assert len({*cand[i].tolist(), int(a[i])}) == k + 2


class Stub(torch.nn.Module):
    """A hand-written 'model' with the ThoughtModel call signature. mode='hop': thought j holds f^j(x)
    (one hop per thought), the answer is the last thought. mode='copy': every thought holds x, the answer
    applies all k hops at the end. mode='bypass': the answer is computed from the prompt alone."""

    def __init__(self, mode, k, N=10):
        super().__init__()
        self.mode, self.k, self.N, self.d = mode, k, N, N

    def forward(self, prompt, T, patch=None):
        N = self.N
        f, x = prompt[:, :N], prompt[:, N + 1]
        oh = lambda v: torch.nn.functional.one_hot(v, N).float()   # noqa: E731
        node = lambda t: t.argmax(-1)                               # noqa: E731
        thoughts = []
        for j in range(1, T + 1):
            if self.mode == "hop":
                prev = node(thoughts[-1]) if thoughts else x
                t = oh(torch.gather(f, 1, prev[:, None])[:, 0])
            else:
                t = oh(node(thoughts[-1])) if thoughts else oh(x)
            if patch and j in patch:
                t = patch[j]
            thoughts.append(t)
        if self.mode == "hop":
            ans = node(thoughts[-1])
        elif self.mode == "copy":
            ans = iterate(f, node(thoughts[-1]), self.k)[:, -1]
        else:
            ans = iterate(f, x, self.k)[:, -1]
        return 10 * oh(ans), thoughts


def test_cross_isr_reads_out_stub_contents():
    k = 3
    cfg = tiny(kstar=k)
    for mode, expect in (("hop", lambda j: j), ("copy", lambda j: 0), ("bypass", lambda j: None)):
        model = Stub(mode, k)
        for j in range(1, k + 1):
            r = metrics.isr_cross(model, cfg, k, j, 300, torch.Generator().manual_seed(j))
            assert r["clean_both_correct"] == 1.0
            if expect(j) is None:
                assert r["shares"]["A"] == 1.0 and r["m_hat"] is None
            else:
                assert r["shares"][str(expect(j))] == 1.0 and r["m_hat"] == expect(j)
            # the shared-function interchange cannot tell 'hop' from 'copy': both give ISR = 1
            s = metrics.isr(model, cfg, k, j, 300, torch.Generator().manual_seed(j))
            assert s["isr"] == (0.0 if mode == "bypass" else 1.0)
