"""src/explore_forced.py on CPU with test_r12's tiny model."""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
pytest.importorskip("transformers")
import explore_forced as E  # noqa: E402
import r12 as M  # noqa: E402
from test_r12 import config, data, model, tok  # noqa: E402,F401

OFF = lambda: torch.autocast("cpu", enabled=False)  # noqa: E731


def test_shares():
    assert [E.share_hidden(r, 0, 3) for r in (1, 2, 3)] == [0, 0, 0] and E.share_hidden(1, 1, 0) == 1
    assert [E.share_hidden(2, 1, e) for e in (0, 4, 9, 20)] == [0.1, 0.5, 1, 1] and E.share_hidden(3, 2, 0) == 1


def test_block_can_be_set_per_row(model, tok, data):  # noqa: F811
    fmt, qs = M.Fmt(tok), data[1][:4]
    ex = [fmt.example(q, 2) for q in qs]
    q, qm = M.left_pad([p for p, _ in ex], fmt.eos, "cpu")
    a, am = M.right_pad([s for _, s in ex], fmt.eos, "cpu")
    with torch.no_grad():
        on, off = (M.token_ce(model, q, qm, a, am, 2, h)[0] for h in (fmt.n_hidden, 0))
        mixed = M.token_ce(model, q, qm, a, am, 2, torch.tensor([fmt.n_hidden, 0, 0, fmt.n_hidden]))[0]
    want = torch.stack([on[0], off[1], off[2], on[3]])
    assert (mixed - want).abs().max() < 1e-5 and (on - off).abs().amax(1).min() > 1e-4   # an untrained model: small


def test_step_without_hint_is_round_12s(tok):  # noqa: F811
    m, fmt = M.build_model("pretrained", 0, tok, config=config(tok)).eval(), M.Fmt(tok)
    qs, g = M.epoch_questions(1, 0, 4, "B"), []
    for f in (lambda: M.train_step(m, fmt, qs, 2, 2, True, 4, OFF, "cpu", 8, 4),
              lambda: E.step(m, fmt, qs, 2, [True] * 8, False, 4, OFF, "cpu", 8, 4),
              lambda: E.step(m, fmt, qs, 2, [True] * 8, True, 4, OFF, "cpu", 8, 4)):
        m.zero_grad()
        f()
        g.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(g[0], g[1], atol=1e-6) and not torch.allclose(g[0], g[2], atol=1e-4)


def run(tmp_path, tok, recipe, accs, monkeypatch, caps=None):  # noqa: F811
    it = iter(accs)
    seen = []
    monkeypatch.setattr(M, "accuracy", lambda mo, f, h, k, s, hidden: (seen.append((k, hidden)), next(it))[1])
    monkeypatch.setattr(E, "RAMP", 2)
    r = E.explore(recipe, str(tmp_path / f"{recipe}.json"), tok, config=config(tok), level="B", micro=4, precision="fp32", device="cpu",
                  batch=4, shard=2, n_graphs=2, n_held=2, caps=caps or {k: 3 for k in range(6)}, log=lambda m: None)
    assert all(h == (k >= 1) for k, h in seen)          # judged with the name hidden from stage 1 on
    return r["outcome"], [(x["stage"], x["share_hidden"], x["hint"]) for x in r["log"]]


def test_stages_end_only_when_mastered(tok, tmp_path, monkeypatch):  # noqa: F811
    o, log = run(tmp_path, tok, 1, [0.5, 0.95, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9], monkeypatch)
    assert o == "learned" and [x[0] for x in log] == [0, 0, 1, 1, 1, 2, 3, 4, 5]
    assert run(tmp_path, tok, 1, [0.95, 0.5, 0.5, 0.5], monkeypatch)[0] == "stuck at stage 1"
    o, log = run(tmp_path, tok, 2, [0.95, 0.95, 0.95] + [0.9] * 4, monkeypatch)
    assert o == "learned" and log[1:3] == [(1, 0.5, False), (1, 1.0, False)]          # not before all are hidden
    o, log = run(tmp_path, tok, 3, [0.95, 0.5, 0.95, 0.5, 0.95] + [0.9] * 4, monkeypatch)
    assert o == "learned" and log[1:5] == [(1, 0.5, True), (1, 1.0, True), (1, 1.0, False), (1, 1.0, False)]
    o, log = run(tmp_path, tok, 3, [0.95, 0.5, 0.95, 0.5, 0.5, 0.5], monkeypatch)
    assert o == "stuck at stage 1" and len(log) == 6                                   # the full cap again without the hint


def test_resume(tok, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(M, "accuracy", lambda *a, **k: 0.95)
    kw = dict(config=config(tok), level="B", micro=4, precision="fp32", device="cpu", batch=4, shard=2, n_graphs=2, n_held=2)
    a = E.explore(1, str(tmp_path / "a.json"), tok, log=lambda m: None, **kw)

    def stop(m):
        if "epoch 4 " in m:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        E.explore(1, str(tmp_path / "b.json"), tok, ckpt=str(tmp_path / "b.pt"), log=stop, **kw)
    b = E.explore(1, str(tmp_path / "b.json"), tok, ckpt=str(tmp_path / "b.pt"), log=lambda m: None, **kw)
    assert [x["loss"] for x in a["log"]] == [x["loss"] for x in b["log"]] and len(a["log"]) == 6
