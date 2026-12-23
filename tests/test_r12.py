"""Round 12 training and measures (src/r12.py) on CPU with a tiny GPT-2 and a small BPE tokenizer. With
R12_TOK_DIR set to a copy of GPT-2's tokenizer, the real tokenizer is checked too."""
import json
import os
import random
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
pytest.importorskip("transformers")
import r12 as M  # noqa: E402
import r12_data as D  # noqa: E402

TINY = {"phase1": 6, "per_stage": 1, "const": 1, "decay": 1, "n_graphs": 4, "n_probe": 3, "n_held": 4, "n_long": 2}


@pytest.fixture(scope="module")
def tok():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast
    _, qs = D.dataset(0, 30)
    b = ByteLevelBPETokenizer()
    b.train_from_iterator([q["visible"] + q["asked"] + "\n".join(q["steps"]) + "\n### " + q["answer"] for q in qs]
                          + [" ".join(D.PEOPLE + D.CONCEPTS)] * 5, vocab_size=300, min_frequency=1, special_tokens=["<|endoftext|>"])
    t = PreTrainedTokenizerFast(tokenizer_object=b._tokenizer, eos_token="<|endoftext|>")
    t.add_tokens([f" {n}" for n in D.PEOPLE] + [M.START, M.END])   # one token per name, as in GPT-2
    return t


def config(tok):
    from transformers import GPT2Config
    return GPT2Config(vocab_size=len(tok), n_positions=1024, n_embd=32, n_layer=2, n_head=2)


@pytest.fixture(scope="module")
def model(tok):
    return M.build_model("pretrained", 0, tok, config=config(tok)).eval()


@pytest.fixture(scope="module")
def data():
    return D.dataset(3, 6)


def test_plan():
    assert [M.plan("F", e) for e in (0, 5, 24, 25, 44, 45, 64)] == \
        [(0, 0, False), (1, 1, True), (4, 4, True), (5, 5, True), (5, 5, True), (5, 5, False), (5, 5, False)]
    assert [M.plan("O", e) for e in (0, 5, 44, 45)] == [(0, 0, False), (1, 1, False), (5, 5, False), (5, 5, False)]
    assert [M.plan("D", e) for e in (0, 5, 44, 45)] == [(0, 0, False), (0, 1, False), (0, 5, False), (5, 5, False)]
    assert M.TOTAL == 65 and 2 * M.N_GRAPHS / M.BATCH == 140
    assert M.lr_at(54, 139, 140, 55, 65) == M.LR and M.lr_at(64, 139, 140, 55, 65) == pytest.approx(M.LR / 1400)


def test_data_stream_is_fresh_shared_and_apart_from_the_held_out_set():
    a, b = M.epoch_questions(1200, 0, 50, "A"), M.epoch_questions(1200, 1, 50, "A")
    assert a == M.epoch_questions(1200, 0, 50, "A") and a != b
    seeds = {s * 100003 + e + i for s in M.SEEDS + list(M.PILOT_SEED.values()) for e in range(65) for i in (0, 1)}
    assert not seeds & {M.HELD_SEED, M.LONG_SEED + 6, M.LONG_SEED + 7}


def naive(model, fmt, q, k, skip, hide, patch=None):
    """Full recomputation, one row, no cache, with an explicit 4D mask."""
    p, s = fmt.example(q, skip)
    wte, n, dt = model.transformer.wte, len(p), torch.float32

    def hidden_states(emb):
        L = emb.shape[1]
        m = torch.full((L, L), torch.finfo(dt).min).triu(1)
        if hide:
            m[n:, n - fmt.n_hidden:n] = torch.finfo(dt).min
        return model.transformer(inputs_embeds=emb, attention_mask=m[None, None], use_cache=False).last_hidden_state
    emb = wte(torch.tensor([p]))
    for j in range(1, k + 1):
        t = hidden_states(emb)[:, -1:]
        emb = torch.cat([emb, patch[j] if patch and j in patch else t], 1)
    h = hidden_states(torch.cat([emb, wte(torch.tensor([s]))], 1))
    return torch.nn.functional.cross_entropy(model.lm_head(h[0, -len(s):-1]), torch.tensor(s[1:]), reduction="none")


@pytest.mark.parametrize("k,skip,hide", [(0, 0, False), (0, 3, False), (2, 2, False), (2, 2, True), (5, 5, True)])
def test_cached_pass_equals_full_recomputation(model, tok, data, k, skip, hide):
    fmt, qs = M.Fmt(tok), data[1][:4]
    ex = [fmt.example(q, skip) for q in qs]
    q, qm = M.left_pad([p for p, _ in ex], fmt.eos, "cpu")
    a, am = M.right_pad([s for _, s in ex], fmt.eos, "cpu")
    with torch.no_grad():
        ce, _ = M.token_ce(model, q, qm, a, am, k, fmt.n_hidden if hide else 0)
        for i, x in enumerate(qs):
            ref = naive(model, fmt, x, k, skip, hide)
            assert torch.allclose(ce[i, :len(ref)], ref, atol=1e-4)


def outputs(model, fmt, q, hide, patch=None):
    p, s = fmt.example(q, M.T, "same")
    ids, m = M.left_pad([p], fmt.eos, "cpu")
    a, am = M.right_pad([s], fmt.eos, "cpu")
    with torch.no_grad():
        return M.token_ce(model, ids, m, a, am, M.T, fmt.n_hidden if hide else 0, patch)


def test_block_sends_the_name_through_thought_1_only(model, tok, data):
    """With the name hidden, a question given its twin's thought 1 is its twin, bit for bit. Open, it is not."""
    fmt = M.Fmt(tok)
    for a, b in zip(data[1][0::2], data[1][1::2]):
        ce_b, th_b = outputs(model, fmt, b, True)
        ce_p, th_p = outputs(model, fmt, a, True, {1: th_b[0]})
        assert torch.equal(ce_p, ce_b) and all(torch.equal(x, y) for x, y in zip(th_p, th_b))
        assert not torch.equal(outputs(model, fmt, a, True)[0], ce_b)
        assert not torch.equal(outputs(model, fmt, a, False, {1: outputs(model, fmt, b, False)[1][0]})[0],
                               outputs(model, fmt, b, False)[0])


def test_generation_equals_teacher_forcing(model, tok, data):
    """Greedy tokens are each the argmax of a full pass over what came before (name hidden)."""
    fmt, q = M.Fmt(tok), data[1][0]
    ids = []
    keep, fmt.extract = fmt.extract, lambda x: ids.append(x) or "x"
    M.generate(model, fmt, [q], 2, 2, True, max_new=8)
    fmt.extract = keep
    out = ids[0]
    p, _ = fmt.example(q, 2)
    a = torch.tensor([[fmt.end] + out])
    ids_, m = M.left_pad([p], fmt.eos, "cpu")
    with torch.no_grad():
        o, mask, pos, n, _ = M.run_latents(model.transformer, ids_, m, 2, a.shape[1], fmt.n_hidden)
        h = model.transformer(inputs_embeds=model.transformer.wte(a), attention_mask=mask, position_ids=pos[:, n:],
                              past_key_values=o.past_key_values).last_hidden_state
    assert model.lm_head(h)[0, :-1].argmax(-1).tolist() == out


def test_swap_and_node_swap_by_construction(tok, data, monkeypatch):
    """Ideal answerers. `mode` says what thought 1 holds; the model reads it and searches the base graph."""
    gs, qs = data
    fmt = M.Fmt(tok)
    index = {id(q): i for i, q in enumerate(qs)}

    def reach(g, label):
        adj, todo, seen = {}, [g["names"].index(label)], set()
        for u, v in g["edges"]:
            adj.setdefault(u, []).append(v)
        while todo:
            x = todo.pop()
            if x not in seen:
                seen.add(x)
                todo += adj.get(x, [])
        return {g["names"][x] for x in seen}
    store = []

    def run(mode):
        def thoughts_of(model, fmt, xs, k=M.T, hidden=False, chunk=100):
            store.clear()
            for q in xs:
                store.append({"name": q["asked"].strip(" ?\n"), "node": q["steps"][0].rstrip(".").split()[-1], "answer": q["answer"]}[mode])
            return torch.arange(len(xs), dtype=torch.float32)[:, None, None].expand(-1, M.T, 1).clone()

        def right(model, fmt, xs, k=M.T, hidden=False, patch=None, chunk=100):
            if patch is None or 1 not in patch:
                return torch.ones(len(xs), dtype=torch.bool)
            res = []
            for x, h in zip(xs, patch[1][:, 0, 0].tolist()):
                held = store[int(h)]
                res.append((held == x["answer"]) if mode == "answer" else x["answer"] in reach(gs[index[id(x)] // 2], held))
            return torch.tensor(res)
        monkeypatch.setattr(M, "thoughts_of", thoughts_of)
        monkeypatch.setattr(M, "right", right)
        monkeypatch.setattr(M, "MIN_ENTRY", 1)
        return M.swap_test(None, fmt, qs), M.node_swap(None, fmt, gs, qs)
    for mode, score in (("name", 0), ("answer", 0), ("node", 1)):
        s, n = run(mode)
        assert s["isr"]["1"] == 1 and s["isr"]["2"] == 0 and s["j_star"] == 1      # all three "use" thought 1
        assert n["score"] == score, mode                                            # only a held step moves the node swap
        assert max(n["by_node"]["control"]["rate"].values()) == 0
    assert n["best"] == {"node": 1, "thought": 1}


def test_measures_run(model, tok, data):
    fmt = M.Fmt(tok)
    assert M.identity_patch(model, fmt, data[1]) and M.identity_patch(model, fmt, data[1], True)
    m = M.measure(model, fmt, "A", n_held=4, n_long=2)
    assert set(m["longer"]) == {"6", "7"} and set(m["ablations"]) == {"1", "2", "3", "4", "5", "all"} and "readout" in m
    d = M.measure(model, fmt, "A", dry=True, n_held=4, n_long=2)
    assert not {"swap", "removed", "ablations", "node_swap", "readout"} & set(d) and d["identity_patch_ok"]


def tiny(tmp, tok, arm="F", dry=False, log=lambda m: None):
    return M.train(arm, 1200, "B", str(tmp), tok, config=config(tok), micro=4, precision="fp32", device="cpu", batch=8,
                   shard=4, sizes=TINY, dry=dry, log=log)


def test_resume_equals_uninterrupted_and_record(tok, tmp_path):
    a = tiny(tmp_path / "a", tok)

    def stop(m):
        if "epoch 4/" in m:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        tiny(tmp_path / "b", tok, log=stop)
    b = tiny(tmp_path / "b", tok)
    assert a["train"]["losses"] == b["train"]["losses"] and b["train"]["resumed_at_epoch"] == [4] and a["swap"] == b["swap"]
    x, y = (torch.load(tmp_path / d / "models" / "F" / "F_s1200.final.pt") for d in "ab")
    assert all(torch.equal(x[k], y[k]) for k in x)
    pr = {p["epoch"]: p for p in a["train"]["probes"]}
    assert pr[6]["hidden"] and "acc_gen_open" in pr[6] and "swap" in pr[6] and "swap" not in pr[3] and "swap" in pr[8]


def test_pilot_keeps_no_use_measure(tok, tmp_path):
    r = json.dumps(tiny(tmp_path, tok, "D", dry=True))
    assert not any(f'"{k}"' in r for k in ("swap", "isr_any", "removed", "ablations", "node_swap", "readout"))


def test_gradients_match_for_any_micro_batch(tok):
    m = M.build_model("pretrained", 0, tok, config=config(tok)).eval()
    fmt, qs, g = M.Fmt(tok), M.epoch_questions(1, 0, 4, "B"), []
    for micro in (4, 2):
        m.zero_grad()
        M.train_step(m, fmt, qs, 2, 2, True, micro, lambda: torch.autocast("cpu", enabled=False), "cpu", 8, 4)
        g.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(g[0], g[1], atol=1e-6)


TOK = os.environ.get("R12_TOK_DIR")


@pytest.mark.skipif(not TOK, reason="R12_TOK_DIR not set")
def test_real_tokenizer():
    from transformers import GPT2TokenizerFast
    t = GPT2TokenizerFast.from_pretrained(TOK)
    t.add_tokens([M.START, M.END])
    fmt = M.Fmt(t)
    assert fmt.n_hidden == 4                                      # name, ?, newline, <start>
    qs = M.epoch_questions(1200, 0, 300, "A") + D.dataset(9, 50, "A", 7)[1]
    assert max(sum(map(len, fmt.example(q, 0))) for q in qs) + M.T < 1024
    q = qs[0]
    p, s = fmt.example(q, 0)
    assert t.decode(p) == q["visible"] + q["asked"] + M.START and t.decode(p[-4:]) == q["asked"] + M.START
    assert fmt.extract(s[1:]) == q["answer"]
    assert max(len(fmt.example(q, 0)[1]) for q in qs[:600]) < M.MAX_NEW


@pytest.mark.parametrize("k", [1, 5])
def test_gradient_reaches_the_hidden_name_through_the_thoughts(tok, data, monkeypatch, k):
    """Added after the pilots: autograd equals finite differences for the name's input embedding when the
    name is hidden, so the only path is through the fed-back thoughts (double precision)."""
    monkeypatch.setattr(torch.Tensor, "float", lambda s, *a, **kw: s)
    m, fmt = M.build_model("pretrained", 0, tok, config=config(tok)).eval().double(), M.Fmt(tok)
    p, s = fmt.example(data[1][0], M.T)
    q, qm = M.left_pad([p], fmt.eos, "cpu")
    a, am = M.right_pad([s], fmt.eos, "cpu")
    delta = torch.zeros(m.config.n_embd, dtype=torch.float64, requires_grad=True)
    wte, at = m.transformer.wte.forward, torch.zeros(1, q.shape[1], 1, dtype=torch.float64)
    at[:, q.shape[1] - fmt.n_hidden] = 1
    monkeypatch.setattr(m.transformer.wte, "forward", lambda x: wte(x) + at * delta if x.shape == q.shape else wte(x))

    def loss():
        return M.token_ce(m, q, qm, a, am, k, fmt.n_hidden)[0].sum()
    g, = torch.autograd.grad(loss(), delta)
    d = torch.randn_like(delta)
    with torch.no_grad():
        delta += 1e-4 * d
        up = loss()
        delta -= 2e-4 * d
        fd = (up - loss()) / 2e-4
    assert g.norm() > 0 and torch.allclose(g @ d, fd, rtol=1e-4)
