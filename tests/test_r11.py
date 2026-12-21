"""Tests for round 11 (GPT-2 with Coconut on ProsQA). They run on CPU with a tiny GPT-2 and a small
byte-level BPE tokenizer trained on synthetic ProsQA-style problems, so they need no download. If
R11_DATA_DIR points at the three ProsQA files, the real data are checked too."""
import json
import os
import random
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
transformers = pytest.importorskip("transformers")
import r11_coconut as R  # noqa: E402

CONCEPTS = ["wumpus", "zhorpus", "yerpus", "sterpus", "hilpus", "rempus", "lorpus", "gerpus", "impus",
            "jelpus", "brimpus", "tumpus", "scrompus", "boompus"]
PEOPLE = ["Sally", "Bob", "Jack", "Alex"]


def make_row(rng, idx=0, depth=3):
    """A small ProsQA-style problem: root -> c1 -> ... -> target; another person -> d1 -> neg."""
    people = rng.sample(PEOPLE, 3)
    concepts = rng.sample(CONCEPTS, 2 * depth + 2)
    sym = people + concepts
    ix = {s: i for i, s in enumerate(sym)}
    path = [people[0]] + concepts[:depth]
    other = [people[1]] + concepts[depth:2 * depth]
    edges = [(ix[a], ix[b]) for a, b in zip(path, path[1:])] + [(ix[a], ix[b]) for a, b in zip(other, other[1:])]
    edges.append((ix[people[2]], ix[concepts[-1]]))
    edges.append((ix[concepts[-1]], ix[concepts[-2]]))
    rng.shuffle(edges)

    def sent(u, v):
        return f"{sym[u]} is a {sym[v]}." if sym[u][0].isupper() else f"Every {sym[u]} is a {sym[v]}."
    target, neg = path[-1], other[-1]
    opts = [target, neg] if rng.random() < 0.5 else [neg, target]
    q = " ".join(sent(u, v) for u, v in edges) + f" Is {people[0]} a {opts[0]} or {opts[1]}?"
    steps = [sent(ix[a], ix[b]) for a, b in zip(path, path[1:])]
    row = {"question": q, "answer": f"{people[0]} is a {target}.", "steps": steps, "idx_to_symbol": sym,
           "edges": [list(e) for e in edges], "root": ix[people[0]], "target": ix[target],
           "neg_target": ix[neg], "idx": idx}
    R.check_row(row)
    return row


@pytest.fixture(scope="module")
def rows():
    rng = random.Random(0)
    return [make_row(rng, i, depth=rng.choice([2, 3])) for i in range(24)]


@pytest.fixture(scope="module")
def tok(rows):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast
    bpe = ByteLevelBPETokenizer()
    texts = [r["question"] + "\n" + "\n".join(r["steps"]) + "\n### " + r["answer"] for r in rows]
    texts += [" ".join(CONCEPTS + PEOPLE)] * 5
    bpe.train_from_iterator(texts, vocab_size=400, min_frequency=1, special_tokens=["<|endoftext|>"])
    t = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>")
    t.add_tokens([R.START, R.END])
    return t


def tiny_config(tok):
    from transformers import GPT2Config
    return GPT2Config(vocab_size=len(tok), n_positions=1024, n_embd=32, n_layer=2, n_head=2)


def tiny_model(tok, seed=0, init="random"):
    m = R.build_model(init, seed, tok, config=tiny_config(tok))
    return m.eval()


# --------------------------------------------------------------------------------------- formats

def coconut_tokens(fmt, row, k, no_cot=False):
    """Coconut's get_cot_latent_dataset (pad_latent_to_max, c_thought 1), with -1 for latent ids."""
    q = fmt.tok.encode(row["question"] + "\n", add_special_tokens=True)
    steps = [fmt.tok.encode(s + "\n", add_special_tokens=False) for s in row["steps"]]
    ans = fmt.tok.encode("### " + row["answer"], add_special_tokens=False) + [fmt.eos]
    if no_cot:
        toks = q + ans
        return toks, [-100] * len(q) + toks[len(q):]
    skip, lat = (100, R.MAX_STAGE) if k > R.MAX_STAGE else (k, k)
    toks = q + [fmt.start] + [-1] * lat + [fmt.end] + [t for s in steps[skip:] for t in s] + ans
    n = len(q) + lat + 2
    return toks, [-100] * n + toks[n:]


def ours(fmt, row, k, thoughts):
    p, s = fmt.example(row, k, thoughts)
    toks = p + [-1] * k + s
    labels = [-100] * (len(p) + k + 1) + s[1:]
    return toks, labels


@pytest.mark.parametrize("k", [0, 1, 2, 3, 6])
def test_format_matches_coconut(rows, tok, k):
    fmt = R.Fmt(tok)
    for r in rows[:8]:
        assert ours(fmt, r, k, True) == coconut_tokens(fmt, r, k)
    # beyond the last stage Coconut skips every step and pads to 6 thoughts: our stage 6 is the same
    assert ours(fmt, rows[0], 6, True) == coconut_tokens(fmt, rows[0], 9)


def test_format_nothought_matches_coconut_no_cot(rows, tok):
    fmt = R.Fmt(tok)
    for r in rows[:8]:
        assert ours(fmt, r, 0, False) == coconut_tokens(fmt, r, 0, no_cot=True)


def test_schedule():
    assert [R.n_latent("coconut", e) for e in range(50)] == [min(e // 5, 6) for e in range(50)]
    assert all(R.n_latent("final", e) == 6 for e in range(50))
    assert all(R.n_latent("nothought", e) == 0 for e in range(50))
    assert R.SEEDS == list(range(1100, 1110))
    assert set(R.ARMS) == {"PC", "SC", "PN", "SN", "PB", "SB", "PW"}
    assert (R.EPOCHS, R.EXTRA_EPOCHS, R.TOTAL_EPOCHS) == (50, 10, 60)


def test_epoch_order_shared_and_deterministic():
    assert R.epoch_order(1100, 3, 50) == R.epoch_order(1100, 3, 50)
    assert R.epoch_order(1100, 3, 50) != R.epoch_order(1100, 4, 50)
    assert sorted(R.epoch_order(1101, 0, 50)) == list(range(50))


# --------------------------------------------------------------------------------- model passes

def naive_ce(model, fmt, row, k, thoughts, patch=None):
    """Full recomputation without a cache or padding: thoughts appended one at a time."""
    p, s = fmt.example(row, k, thoughts)
    emb = model.transformer.wte(torch.tensor([p]))
    th = []
    for j in range(1, k + 1):
        h = model.transformer(inputs_embeds=emb).last_hidden_state[:, -1:]
        if patch and j in patch:
            h = patch[j]
        th.append(h)
        emb = torch.cat([emb, h], 1)
    emb = torch.cat([emb, model.transformer.wte(torch.tensor([s]))], 1)
    logits = model(inputs_embeds=emb).logits[0, -len(s):-1]
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor(s[1:]), reduction="none")
    return ce, th


@pytest.mark.parametrize("k,thoughts", [(0, False), (0, True), (2, True), (6, True)])
def test_cached_padded_pass_equals_full_recomputation(rows, tok, k, thoughts):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    sub = rows[:5]
    ex = [fmt.example(r, k, thoughts) for r in sub]
    q, qm = R.left_pad([p for p, _ in ex], fmt.eos, "cpu")
    a, am = R.right_pad([s for _, s in ex], fmt.eos, "cpu")
    with torch.no_grad():
        ce, th = R.token_ce(model, q, qm, a, am, k)
        for i, r in enumerate(sub):
            ref, rth = naive_ce(model, fmt, r, k, thoughts)
            n = len(ex[i][1]) - 1
            assert torch.allclose(ce[i, :n], ref, atol=1e-5)
            assert torch.all(ce[i, n:] == 0)
            for j in range(k):
                assert torch.allclose(th[j][i], rth[j][0], atol=1e-5)


def test_patch_changes_only_later_thoughts(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    ex = [fmt.example(r, 6, True) for r in rows[:4]]
    q, qm = R.left_pad([p for p, _ in ex], fmt.eos, "cpu")
    with torch.no_grad():
        _, _, _, _, th = R.run_latents(model.transformer, q, qm, 6, 0)
        noise = torch.randn_like(th[2])
        _, _, _, _, tp = R.run_latents(model.transformer, q, qm, 6, 0, patch={3: noise})
    for j in range(2):
        assert torch.equal(th[j], tp[j])
    assert torch.equal(tp[2], noise)
    assert not torch.allclose(th[3], tp[3])


def test_patched_scores_equal_naive_patched(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    r, d = rows[0], rows[1]
    with torch.no_grad():
        _, dth = naive_ce(model, fmt, d, 6, True)
        cands = [[R.answer_text(r, R.options(r)[0]), R.answer_text(r, R.options(r)[1])]]
        sc, _ = R.choice_scores(model, fmt, [r], cands, 6, True, {2: dth[1]})
        for c in range(2):
            ref, _ = naive_ce(model, fmt, dict(r, answer=cands[0][c], steps=[]), 6, True, {2: dth[1]})
            assert torch.allclose(sc[0, c], -ref.sum(), atol=1e-4)


def test_identity_patch_bitwise(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    assert R.identity_patch(model, fmt, rows[:6])


def naive_greedy(model, fmt, row, k, thoughts, max_new=R.MAX_NEW):
    p, s = fmt.example(row, k, thoughts)
    emb = model.transformer.wte(torch.tensor([p]))
    for _ in range(k):
        emb = torch.cat([emb, model.transformer(inputs_embeds=emb).last_hidden_state[:, -1:]], 1)
    nxt, out = s[0], []
    for _ in range(max_new):
        emb = torch.cat([emb, model.transformer.wte(torch.tensor([[nxt]]))], 1)
        nxt = model(inputs_embeds=emb).logits[0, -1].argmax().item()
        if nxt == fmt.eos:
            break
        out.append(nxt)
    return fmt.extract(out)


@pytest.mark.parametrize("k,thoughts", [(0, False), (1, True), (6, True)])
def test_batched_generation_equals_naive_greedy(rows, tok, k, thoughts):
    model, fmt = tiny_model(tok, seed=3), R.Fmt(tok)
    sub = rows[:4]
    with torch.no_grad():
        got = R.generate(model, fmt, sub, k, thoughts, max_new=12, chunk=3)
        ref = [naive_greedy(model, fmt, r, k, thoughts, max_new=12) for r in sub]
    assert got == ref


def test_generation_finds_trained_answer(rows, tok):
    """A model trained briefly on one problem's answer writes it back, and accuracy counts it."""
    model, fmt = tiny_model(tok, seed=1), R.Fmt(tok)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    r = rows[0]
    for _ in range(150):
        opt.zero_grad()
        R.train_step(model, fmt, [r] * 4, 6, True, 4, lambda: torch.autocast("cpu", enabled=False), "cpu",
                     batch=4, shard=4)
        opt.step()
    model.eval()
    assert R.generate(model, fmt, [r], 6, True)[0] == r["answer"]
    assert R.accuracy_choice(model, fmt, [r], 6, True) == [True]


# ------------------------------------------------------------------------------------------ loss

def test_shard_denominators():
    d = R.shard_denominators([1, 2, 3, 4, 5, 6, 7, 8], batch=8, shard=2)
    assert d == [3 * 4, 3 * 4, 7 * 4, 7 * 4, 11 * 4, 11 * 4, 15 * 4, 15 * 4]


def test_loss_is_coconut_ddp_mean_for_any_micro_batch(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)  # eval mode: no dropout
    amp = lambda: torch.autocast("cpu", enabled=False)  # noqa: E731
    batch = rows[:8]
    grads, vals = [], []
    for micro in (1, 2, 4):
        model.zero_grad()
        vals.append(R.train_step(model, fmt, batch, 2, True, micro, amp, "cpu", batch=8, shard=4))
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    for g, v in zip(grads[1:], vals[1:]):
        assert torch.allclose(g, grads[0], atol=1e-6) and abs(v - vals[0]) < 1e-5
    # direct: mean over the two shards of 4 of each shard's token mean
    ex = [fmt.example(r, 2, True) for r in batch]
    shard_means = []
    with torch.no_grad():
        for s in (0, 4):
            q, qm = R.left_pad([p for p, _ in ex[s:s + 4]], fmt.eos, "cpu")
            a, am = R.right_pad([x for _, x in ex[s:s + 4]], fmt.eos, "cpu")
            ce, _ = R.token_ce(model, q, qm, a, am, 2)
            shard_means.append(ce.sum() / (am[:, 1:].sum()))
    assert abs(vals[0] - (sum(shard_means) / 2).item()) < 1e-5


# ---------------------------------------------------------------------------------- swap pairs

def test_partner_flips_answer_and_changes_only_the_asked_name(rows):
    for i, a in enumerate(rows):
        b = R.partner(a, random.Random(i))
        sym = a["idx_to_symbol"]
        assert b["question"].rsplit(" Is ", 1)[0] == a["question"].rsplit(" Is ", 1)[0]
        assert b["question"].endswith(f"Is {sym[b['root']]} a " + a["question"].split(f"Is {sym[a['root']]} a ")[-1])
        assert R.options(b) == R.options(a)[::-1]
        assert b["target"] in R.distances(b, b["root"]) and b["neg_target"] not in R.distances(b, b["root"])
        assert sym[b["root"]][0].isupper() and b["root"] != a["root"]


def test_swap_pairs_both_directions_and_fixed(rows):
    p1, p2 = R.swap_pairs(rows), R.swap_pairs(rows)
    assert len(p1) == 2 * len(rows)
    for (a, b), (b2, a2) in zip(p1[0::2], p1[1::2]):
        assert a is a2 and b is b2
    assert [b["question"] for _, b in p1] == [b["question"] for _, b in p2]


def test_swap_test_structure(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    res = R.swap_test(model, fmt, R.swap_pairs(rows[:6]), chunk=4)
    assert res["n_pairs"] == 12 and set(res["per_thought"]) == {str(j) for j in range(1, 7)}
    for v in res["per_thought"].values():
        assert 0 <= v["isr"] <= 1 and sum(v["gen"].values()) == 12
    assert res["isr_any"] == max(v["isr"] for v in res["per_thought"].values())


def test_swap_of_own_thought_scores_base(rows, tok):
    """With donor = base (same problem), the patched run is the clean run: never 'donor' unless the
    clean run prefers the wrong option, and the outcome matches clean forced choice."""
    model, fmt = tiny_model(tok, seed=5), R.Fmt(tok)
    sub = rows[:6]
    pairs = [(a, R.partner(a, random.Random(0))) for a in sub]
    # donor's thoughts equal the base's own thoughts when the donor is the base itself
    th_self = R.clean_thoughts(model, fmt, sub, 6)
    ok = R.accuracy_choice(model, fmt, sub, 6, True)
    for j in range(1, 7):
        patched = R.accuracy_choice(model, fmt, sub, 6, True, {j: th_self[:, j - 1:j]})
        assert patched == ok
    assert len(pairs) == 6


def test_entity_groups():
    """Person A -> x -> y (answer); x -> w; A -> v. Hop 1: correct next x, wrong neighbour v;
    hop 2: correct next y, wrong neighbour w."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(["<eos>", "ĠA", "Ġx", "Ġy", "Ġw", "Ġv", "Ġq"])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    fmt = type("F", (), {"enc": lambda self, s: tk.encode(s).ids})()
    row = {"idx_to_symbol": ["A", "x", "y", "w", "v", "q"], "edges": [[0, 1], [1, 2], [1, 3], [0, 4]],
           "root": 0, "target": 2, "neg_target": 5,
           "steps": ["A is a x.", "Every x is a y."]}
    nodes, ids, masks = R.entity_nodes(fmt, row)
    name = lambda m: {row["idx_to_symbol"][n] for n, b in zip(nodes, m) if b}  # noqa: E731
    fr, re_, pa, ta, wr = masks[1]
    assert name(fr) == {"x", "v"} and name(re_) == {"x", "v"} and name(pa) == {"x"} and name(ta) == {"y"}
    assert name(wr) == {"v"}
    fr, re_, pa, ta, wr = masks[2]
    assert name(fr) == {"y", "w"} and name(re_) == {"x", "v", "y", "w"} and name(pa) == {"y"}
    assert name(wr) == {"w"}
    assert not any(masks[3][2]) and not any(masks[3][4])


def test_readout_shares(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    out = R.readout(model, fmt, rows[:6])
    for j, a in out.items():
        assert 0 <= a["frontier"] <= a["reached"] + 1e-9 <= 1 + 1e-6
        assert a["n"] > 0


def test_layer_readout_last_layer_equals_readout(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    a = R.readout(model, fmt, rows[:5])
    b = R.readout_layers(model, fmt, rows[:5], chunk=2)
    L = str(len(model.transformer.h))
    for j in a:
        assert set(b[j]) == {str(l) for l in range(int(L) + 1)}
        for key in R.KEYS:
            assert b[j][L][key] == pytest.approx(a[j][key], abs=1e-5)


def test_erase_all_formats(rows, tok):
    model, fmt = tiny_model(tok, seed=2), R.Fmt(tok)
    e = R.erase_all(model, fmt, rows[:4])
    qo = R.generate(model, fmt, rows[:4], 0, False)
    mo = R.generate(model, fmt, rows[:4], 0, True)
    assert e["gen_question_only"] == sum(a == r["answer"] for a, r in zip(qo, rows[:4])) / 4
    assert e["gen_markers_only"] == sum(a == r["answer"] for a, r in zip(mo, rows[:4])) / 4
    assert e["choice_question_only"] == sum(R.accuracy_choice(model, fmt, rows[:4], 0, False)) / 4
    assert e["choice_markers_only"] == sum(R.accuracy_choice(model, fmt, rows[:4], 0, True)) / 4
    assert fmt.example(rows[0], 0, False)[0] == fmt.question(rows[0])[:-1]
    assert fmt.example(rows[0], 0, True)[0][-1] == fmt.start


def test_distances():
    row = {"idx_to_symbol": ["A", "x", "y", "z"], "edges": [[0, 1], [1, 2], [0, 2], [2, 3]]}
    assert R.distances(row, 0) == {0: 0, 1: 1, 2: 1, 3: 2}


def test_measure_keys(rows, tok):
    model, fmt = tiny_model(tok), R.Fmt(tok)
    m = R.measure(model, fmt, "coconut", rows[:6], chunk=4)
    for key in ("acc_gen", "acc_choice", "acc_choice_partners", "identity_patch_ok", "swap", "ablations", "readout"):
        assert key in m
    assert m["identity_patch_ok"] is True
    b = R.measure(model, fmt, "nothought", rows[:6], chunk=4)
    assert "swap" not in b and "acc_gen" in b


# -------------------------------------------------------------------------------------- training

def run_tiny(tmp, arm, rows, tok, seed=1100, epochs=2, log=print, dry=False):
    return R.train(arm, seed, str(tmp), (rows[:16], rows[16:20], rows[20:24]), tok, config=tiny_config(tok),
                   micro=2, precision="fp32", device="cpu", epochs=epochs, coconut_epochs=1, batch=8, shard=4,
                   steps_per_epoch=2, chunk=4, dry=dry, log=log)


def test_resume_equals_uninterrupted(rows, tok, tmp_path):
    a = run_tiny(tmp_path / "a", "SC", rows, tok)

    class Stop(Exception):
        pass

    def stop_after_first(msg):
        if "epoch 1/2" in msg:
            raise Stop

    with pytest.raises(Stop):
        run_tiny(tmp_path / "b", "SC", rows, tok, log=stop_after_first)
    assert os.path.exists(tmp_path / "b" / "models" / "SC" / "SC_s1100.ckpt.pt")
    b = run_tiny(tmp_path / "b", "SC", rows, tok)
    sa = torch.load(tmp_path / "a" / "models" / "SC" / "SC_s1100.final.pt")
    sb = torch.load(tmp_path / "b" / "models" / "SC" / "SC_s1100.final.pt")
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a["train"]["losses"] == b["train"]["losses"] and b["train"]["resumed_at_epoch"] == [1]
    assert not os.path.exists(tmp_path / "b" / "models" / "SC" / "SC_s1100.ckpt.pt")
    assert a["swap"] == b["swap"]


def test_optimizer_reset_every_epoch(rows, tok, tmp_path, monkeypatch):
    made = []
    real = torch.optim.AdamW

    def counting(*args, **kw):
        made.append(kw)
        return real(*args, **kw)
    monkeypatch.setattr(torch.optim, "AdamW", counting)
    run_tiny(tmp_path, "PN", rows, tok, epochs=3)
    assert len(made) == 3 and all(m == {"lr": 1e-4, "weight_decay": 0.01} for m in made)


def test_lr_schedule():
    per, ce, ep = 139, 50, 60
    assert R.lr_at(0, 0, per, ce, ep) == R.LR and R.lr_at(49, 138, per, ce, ep) == R.LR
    assert R.lr_at(50, 0, per, ce, ep) == R.LR
    T = 10 * per
    assert R.lr_at(59, 138, per, ce, ep) == pytest.approx(R.LR / T)
    lrs = [R.lr_at(e, b, per, ce, ep) for e in range(50, 60) for b in range(per)]
    assert all(a > b for a, b in zip(lrs, lrs[1:])) and len(lrs) == T


def test_lr_is_applied(rows, tok, tmp_path, monkeypatch):
    seen = []
    real_step = torch.optim.AdamW.step

    def step(self, *a, **kw):
        seen.append(self.param_groups[0]["lr"])
        return real_step(self, *a, **kw)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    run_tiny(tmp_path, "SB", rows, tok, epochs=3)  # 1 Coconut epoch, then 2 extra epochs of 2 steps
    assert seen == pytest.approx([1e-4, 1e-4, 1e-4, 0.75e-4, 0.5e-4, 0.25e-4])


def test_pw_starts_from_pb(rows, tok, tmp_path):
    run_tiny(tmp_path, "PB", rows, tok)
    pb = torch.load(tmp_path / "models" / "PB" / "PB_s1100.final.pt")
    m = R.build_model("PB", 1100, tok, config=tiny_config(tok),
                      start_state=str(tmp_path / "models" / "PB" / "PB_s1100.final.pt"))
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in pb.items())
    rec = run_tiny(tmp_path, "PW", rows, tok)
    assert rec["start_state"].endswith(os.path.join("PB", "PB_s1100.final.pt"))


def test_same_seed_same_random_init(tok):
    a = R.build_model("random", 1101, tok, config=tiny_config(tok))
    b = R.build_model("random", 1101, tok, config=tiny_config(tok))
    c = R.build_model("random", 1102, tok, config=tiny_config(tok))
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert not torch.equal(a.transformer.h[0].attn.c_attn.weight, c.transformer.h[0].attn.c_attn.weight)


def test_record_and_dry_run(rows, tok, tmp_path):
    rec = run_tiny(tmp_path, "SN", rows, tok)
    on_disk = json.load(open(tmp_path / "SN" / "SN_s1100.json"))
    assert on_disk["arm"] == "SN" and on_disk["schedule"] == "final" and len(on_disk["train"]["losses"]) == 4
    at = on_disk["train"]["at_coconut_end"]
    assert at["epoch"] == 1 and "acc_choice" in at
    assert set(at["erase_all"]) == {"gen_question_only", "gen_markers_only", "choice_question_only",
                                     "choice_markers_only"}
    assert on_disk["n_heldout"] == 8 and "erase_all" in on_disk and "readout_layers" in on_disk
    assert [v["epoch"] for v in on_disk["train"]["valid"]] == [2]
    assert "swap" in rec
    dry = run_tiny(tmp_path / "dry", "SN", rows, tok, seed=990, dry=True)
    assert dry["dry_run"] and "swap" not in dry and "readout" not in dry and "ablations" not in dry
    assert "erase_all" not in dry and "erase_all" not in dry["train"]["at_coconut_end"]
    assert "readout_layers" not in dry
    assert "acc_gen" in dry and dry["identity_patch_ok"] is True


# ------------------------------------------------------------------------------------- real data

DATA = os.environ.get("R11_DATA_DIR")


@pytest.mark.skipif(not DATA, reason="R11_DATA_DIR not set")
def test_real_data_checksums_formats_and_partners():
    splits = {s: R.load_split(DATA, s) for s in ("train", "valid", "test")}
    assert [len(splits[s]) for s in ("train", "valid", "test")] == [17886, 300, 500]
    pairs = R.swap_pairs(splits["test"])
    assert len(pairs) == 1000
    flips = sum(R.options(a)[0] == R.options(b)[1] for a, b in pairs)
    assert flips == 1000
    for s in splits.values():
        for r in s:
            assert 3 <= len(r["steps"]) <= 6
            R.partner(r, random.Random(0))  # every problem has a partner


def no_candidate_separates(a, b):
    """The causal readout needs a node the donor reaches whose own reachability picks the base's
    answer. Every node the donor reaches leads only to the donor's answer, so none can."""
    reach_b = R.distances(b, b["root"])
    for n in reach_b:
        r = R.distances(a, n)
        if a["target"] in r:  # the base's answer, reachable from a donor node
            return False
    return True


def test_causal_readout_has_no_separating_pairs_synthetic(rows):
    pairs = R.swap_pairs(rows)
    assert all(no_candidate_separates(a, b) for a, b in pairs)


@pytest.mark.skipif(not DATA, reason="R11_DATA_DIR not set")
def test_causal_readout_has_no_separating_pairs_real():
    held = R.heldout(R.load_split(DATA, "valid"), R.load_split(DATA, "test"))
    pairs = R.swap_pairs(held)
    assert len(pairs) == 1600 and all(no_candidate_separates(a, b) for a, b in pairs)
