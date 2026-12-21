"""Round 11 (PREREG_R11.md): GPT-2 trained with Coconut on ProsQA, from pretrained and from random
weights, with and without Coconut's curriculum, and matched models without thoughts.

Format and training follow the ProsQA config of github.com/facebookresearch/coconut (MIT license; data
pinned at COCONUT_COMMIT): at stage k the first k reasoning steps are replaced by k continuous thoughts
and the rest stay written,

    question\\n <start> [thought]*k <end> steps[k:] ### answer <eos>

(every ProsQA example has 3 to 6 steps; from stage 6 on nothing is written). 50 epochs, 5 per stage, at
most 6 thoughts, then 10 extra epochs at the final format with the learning rate decayed linearly to 0
(round 4's rule for fully trained models, applied to every arm). AdamW (lr 1e-4, weight decay 0.01) re-created at the start of every epoch (Coconut's
reset_optimizer, which runs inside its epoch loop), effective batch 128 with the loss averaged as on 4
GPUs x 32 (the token mean of each block of 32, averaged over the 4 blocks), whatever the micro-batch.
A thought is the final hidden state (after the last layer norm) at the previous position, fed back as
the next input embedding; gradients flow through it. The code is our own.

Arms (seeds 1100-1109 in every arm):
  PC  pretrained GPT-2, Coconut's curriculum
  SC  random initialisation, Coconut's curriculum
  PN  pretrained, 6 thoughts from the first step (no curriculum)
  SN  random initialisation, no curriculum
  PB  pretrained, no thoughts (question\\n ### answer, as Coconut's no-CoT baseline)
  SB  random initialisation, no thoughts
  PW  Coconut's curriculum, started from the fully trained PB model of the same seed

Every measure uses the 800 held-out problems (validation and test; no run trains on them). Use is
measured with a swap test built for ProsQA. Every held-out problem asks "Is R a X or Y?" about a
person R who reaches exactly one of X and Y. Its partner B is the same text with R replaced, in the
question only, by another person of the same graph who reaches the other option and not the first
(every problem in all three splits has one). Thought j of the donor's run replaces thought j of the
base run (later thoughts recomputed); the answer is scored as a forced choice between "R is a X." and
"R is a Y." (summed log-probability of the answer tokens). Outcome "donor" = the donor's option wins.

Usage:
  python src/r11_coconut.py fetch --data_dir DIR
  python src/r11_coconut.py train --arm PC --seed 1100 --root results_r11 --data_dir DIR \\
      --model_dir GPT2_DIR [--model_root DIR] [--micro_batch 32] [--dry]
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import deque

import torch
import torch.nn.functional as F

COCONUT_COMMIT = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
DATA_URL = "https://raw.githubusercontent.com/facebookresearch/coconut/{}/data/prosqa_{}.json"
DATA_SHA256 = {
    "train": "99e40ce7e9107fd02e35bcd78a7a4479bd57f415bab0a6efd37cc11a72e594f6",
    "valid": "c74e0de24f1e90ec48b1a993e6458a7be4caeef3928f5104e3c2e45d689a5249",
    "test": "82ddc0afe6ee30eb31bb16fa208e293e55278a20fa987098d48519cae7e12680",
}
START, END = "<|start-latent|>", "<|end-latent|>"
EPOCHS, EPOCHS_PER_STAGE, MAX_STAGE = 50, 5, 6   # Coconut's schedule
EXTRA_EPOCHS = 10                                 # then the learning rate decays linearly to 0
TOTAL_EPOCHS = EPOCHS + EXTRA_EPOCHS
BATCH, SHARD = 128, 32
LR, WD = 1e-4, 0.01
MAX_NEW = 128           # Coconut's generation length for ProsQA
EVAL_EVERY = 5          # epochs between validation checks (monitoring only)
PAIR_SEED = 11          # fixes the partner of every held-out problem, the same in every run
SEEDS = list(range(1100, 1110))
ARMS = {
    "PC": {"init": "pretrained", "schedule": "coconut"},
    "SC": {"init": "random", "schedule": "coconut"},
    "PN": {"init": "pretrained", "schedule": "final"},
    "SN": {"init": "random", "schedule": "final"},
    "PB": {"init": "pretrained", "schedule": "nothought"},
    "SB": {"init": "random", "schedule": "nothought"},
    "PW": {"init": "PB", "schedule": "coconut"},
}
QUESTION_RE = re.compile(r"Is (\S+) a (\S+) or (\S+)\?$")


# ----------------------------------------------------------------------------------------------- data

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(data_dir):
    import urllib.request
    os.makedirs(data_dir, exist_ok=True)
    for split, digest in DATA_SHA256.items():
        path = os.path.join(data_dir, f"prosqa_{split}.json")
        if not (os.path.exists(path) and sha256(path) == digest):
            urllib.request.urlretrieve(DATA_URL.format(COCONUT_COMMIT, split), path)
        assert sha256(path) == digest, f"checksum mismatch for {path}"
        print(f"{path} ok")


def load_split(data_dir, split, verify=True):
    path = os.path.join(data_dir, f"prosqa_{split}.json")
    if verify:
        assert sha256(path) == DATA_SHA256[split], f"checksum mismatch for {path}"
    with open(path) as f:
        rows = json.load(f)
    for r in rows:
        check_row(r)
    return rows


def adjacency(row):
    adj = {i: [] for i in range(len(row["idx_to_symbol"]))}
    for u, v in row["edges"]:
        adj[u].append(v)
    return adj


def distances(row, src):
    """Shortest number of hops from src to every reachable node (src itself at 0)."""
    adj, dist, todo = adjacency(row), {src: 0}, deque([src])
    while todo:
        x = todo.popleft()
        for y in adj[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                todo.append(y)
    return dist


def check_row(row):
    sym = row["idx_to_symbol"]
    m = QUESTION_RE.search(row["question"])
    assert m, row["question"][-80:]
    root, o1, o2 = m.groups()
    assert root == sym[row["root"]] and {o1, o2} == {sym[row["target"]], sym[row["neg_target"]]}
    assert row["answer"] == f"{sym[row['root']]} is a {sym[row['target']]}."
    reach = distances(row, row["root"])
    assert row["target"] in reach and row["neg_target"] not in reach


def options(row):
    """(correct option, wrong option) names."""
    sym = row["idx_to_symbol"]
    return sym[row["target"]], sym[row["neg_target"]]


def answer_text(row, concept):
    return f"{row['idx_to_symbol'][row['root']]} is a {concept}."


def persons(row):
    return [i for i, s in enumerate(row["idx_to_symbol"]) if s[0].isupper()]


def partner(row, rng):
    """The same problem asked about another person of the graph who reaches the wrong option and not
    the right one. Only the name in the final question changes; target and neg_target swap."""
    good = [p for p in persons(row) if p != row["root"]
            and row["neg_target"] in distances(row, p) and row["target"] not in distances(row, p)]
    assert good, "no partner"
    p = rng.choice(sorted(good))
    sym = row["idx_to_symbol"]
    old = f"Is {sym[row['root']]} a "
    i = row["question"].rindex(old)
    q = row["question"][:i] + f"Is {sym[p]} a " + row["question"][i + len(old):]
    b = dict(row, question=q, root=p, target=row["neg_target"], neg_target=row["target"],
             answer=f"{sym[p]} is a {sym[row['neg_target']]}.", steps=[], partner_of=row.get("idx"))
    check_row(b)
    return b


def heldout(valid_rows, test_rows):
    return list(valid_rows) + list(test_rows)


def swap_pairs(test_rows):
    """Ordered (base, donor) pairs: each problem with its partner, in both directions."""
    pairs = []
    for i, a in enumerate(test_rows):
        b = partner(a, random.Random(PAIR_SEED * 100003 + i))
        pairs += [(a, b), (b, a)]
    return pairs


def epoch_order(seed, epoch, n):
    order = list(range(n))
    random.Random(seed * 100003 + epoch).shuffle(order)
    return order


def n_latent(schedule, epoch):
    if schedule == "nothought":
        return 0
    if schedule == "final":
        return MAX_STAGE
    return min(epoch // EPOCHS_PER_STAGE, MAX_STAGE)


# ------------------------------------------------------------------------------------------ formats

class Fmt:
    """Token layout. With thoughts: prefix = question\\n <start>; then the thoughts; suffix = <end>
    steps[k:] ### answer <eos>. Without: prefix = question minus its final newline token; suffix =
    that token, ### answer <eos> (so labels start at the answer, as in Coconut's no-CoT baseline). The
    first suffix token is never a label."""

    def __init__(self, tok):
        self.tok = tok
        self.start, self.end = tok.convert_tokens_to_ids([START, END])
        self.eos = tok.eos_token_id

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def question(self, row):
        return self.enc(row["question"] + "\n")

    def answer(self, text):
        return self.enc("### " + text) + [self.eos]

    def steps(self, row, k):
        return [t for s in row["steps"][k:] for t in self.enc(s + "\n")]

    def example(self, row, k, thoughts, answer=None):
        q, a = self.question(row), self.answer(row["answer"] if answer is None else answer)
        if not thoughts:
            return q[:-1], q[-1:] + a
        return q + [self.start], [self.end] + self.steps(row, k) + a

    def extract(self, ids):
        """Coconut's answer extraction: the text after the last '#', commas removed, stripped."""
        text = self.tok.decode(ids, skip_special_tokens=True)
        return text.split("#")[-1].replace(",", "").strip()


def left_pad(seqs, pad, device):
    n = max(len(s) for s in seqs)
    ids = torch.tensor([[pad] * (n - len(s)) + list(s) for s in seqs], device=device)
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=device)
    return ids, mask


def right_pad(seqs, pad, device):
    n = max(len(s) for s in seqs)
    ids = torch.tensor([list(s) + [pad] * (n - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=device)
    return ids, mask


# ------------------------------------------------------------------------------------------- model

def build_model(init, seed, tok, model_dir=None, config=None, start_state=None):
    """GPT-2 with the two marker tokens added (default mean resizing). init: 'pretrained' (weights
    from model_dir), 'random' (config from model_dir or `config`, seeded by `seed`), or 'PB' (pretrained
    architecture, then the state dict at start_state)."""
    from transformers import GPT2Config, GPT2LMHeadModel
    if START not in tok.get_vocab():
        tok.add_tokens([START, END])
    torch.manual_seed(seed)
    if init in ("pretrained", "PB"):
        model = GPT2LMHeadModel.from_pretrained(model_dir) if config is None else GPT2LMHeadModel(config)
    elif init == "random":
        model = GPT2LMHeadModel(config if config is not None else GPT2Config.from_pretrained(model_dir))
    else:
        raise ValueError(init)
    if model.get_input_embeddings().weight.shape[0] != len(tok):
        model.resize_token_embeddings(len(tok))
    if init == "PB":
        assert start_state, "PW needs the PB model of the same seed"
        model.load_state_dict(torch.load(start_state, map_location="cpu"))
    return model


def run_latents(body, q, qm, k, n_after, patch=None):
    """Question pass, then k passes that feed the last hidden state back as the next input.
    patch: {j: tensor (B or 1, 1, d)} replaces thought j (1-based) before it is fed back.
    Returns (output, mask, positions, length so far, thoughts)."""
    mask = torch.cat([qm, qm.new_ones(qm.shape[0], k + n_after)], 1)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    n = q.shape[1]
    out = body(inputs_embeds=body.wte(q), attention_mask=mask[:, :n], position_ids=pos[:, :n],
               use_cache=True)
    thoughts = []
    for j in range(1, k + 1):
        t = out.last_hidden_state[:, -1:, :]
        if patch is not None and j in patch:
            t = patch[j].to(t.dtype).expand_as(t)
        thoughts.append(t)
        out = body(inputs_embeds=t, attention_mask=mask[:, :n + 1], position_ids=pos[:, n:n + 1],
                   past_key_values=out.past_key_values, use_cache=True)
        n += 1
    return out, mask, pos, n, thoughts


def token_ce(model, q, qm, a, am, k, patch=None):
    """Per-token cross-entropy of suffix tokens 1.. (B, len-1), zero where padded; and the thoughts."""
    body = model.transformer
    out, mask, pos, n, thoughts = run_latents(body, q, qm, k, a.shape[1], patch)
    out = body(inputs_embeds=body.wte(a), attention_mask=mask, position_ids=pos[:, n:],
               past_key_values=out.past_key_values, use_cache=False)
    logits = model.lm_head(out.last_hidden_state[:, :-1]).float()
    labels = a[:, 1:].masked_fill(am[:, 1:] == 0, -100)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none")
    return ce.view(a.shape[0], -1), thoughts


# -------------------------------------------------------------------------------------- inference

@torch.no_grad()
def generate(model, fmt, rows, k, thoughts, max_new=MAX_NEW, patch=None, chunk=100):
    """Greedy decoding from the first suffix token, Coconut style. Returns extracted answers."""
    device = next(model.parameters()).device
    body, outs = model.transformer, []
    for s in range(0, len(rows), chunk):
        sub = rows[s:s + chunk]
        ex = [fmt.example(r, k, thoughts) for r in sub]
        q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
        pt = None if patch is None else {j: v[s:s + chunk] if v.shape[0] > 1 else v for j, v in patch.items()}
        out, mask, pos, n, _ = run_latents(body, q, qm, k, max_new + 1, pt)
        nxt = torch.tensor([[e[1][0]] for e in ex], device=device)
        past, toks = out.past_key_values, []
        done = torch.zeros(len(sub), dtype=torch.bool, device=device)
        for _ in range(max_new):
            o = body(inputs_embeds=body.wte(nxt), attention_mask=mask[:, :n + 1],
                     position_ids=pos[:, n:n + 1], past_key_values=past, use_cache=True)
            past, n = o.past_key_values, n + 1
            nxt = model.lm_head(o.last_hidden_state[:, -1:]).argmax(-1)
            nxt = nxt.masked_fill(done[:, None], fmt.eos)
            toks.append(nxt)
            done |= nxt[:, 0] == fmt.eos
            if done.all():
                break
        gen = torch.cat(toks, 1).tolist()
        for g in gen:
            g = g[:g.index(fmt.eos)] if fmt.eos in g else g
            outs.append(fmt.extract(g))
    return outs


@torch.no_grad()
def choice_scores(model, fmt, rows, cands, k, thoughts, patch=None):
    """Summed log-probability of each candidate answer (after `### `, through <eos>) at the final
    format (k thoughts, no written steps). rows: B rows; cands: B lists of C answer strings; patch
    tensors have batch B or 1. Returns (B, C) scores and the clean thoughts of the run."""
    device = next(model.parameters()).device
    C = len(cands[0])
    pre, suf = [], []
    for r, cs in zip(rows, cands):
        for c in cs:
            p, s = fmt.example(dict(r, steps=[]), k, thoughts, answer=c)
            pre.append(p)
            suf.append(s)
    q, qm = left_pad(pre, fmt.eos, device)
    a, am = right_pad(suf, fmt.eos, device)
    pt = None
    if patch is not None:
        pt = {j: (v.repeat_interleave(C, 0) if v.shape[0] > 1 else v) for j, v in patch.items()}
    ce, th = token_ce(model, q, qm, a, am, k, pt)
    scores = -ce.sum(1).view(len(rows), C)
    return scores, [t[::C] for t in th]


def chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


@torch.no_grad()
def accuracy_choice(model, fmt, rows, k, thoughts, patch=None, chunk=50):
    """Forced choice between the right and the wrong option; per-problem correctness."""
    ok = []
    for sl in chunks(len(rows), chunk):
        sub = rows[sl]
        cands = [[answer_text(r, options(r)[0]), answer_text(r, options(r)[1])] for r in sub]
        pt = None if patch is None else {j: (v[sl] if v.shape[0] > 1 else v) for j, v in patch.items()}
        sc, _ = choice_scores(model, fmt, sub, cands, k, thoughts, pt)
        ok += (sc[:, 0] > sc[:, 1]).tolist()
    return ok


@torch.no_grad()
def clean_thoughts(model, fmt, rows, k, chunk=50):
    device = next(model.parameters()).device
    out = []
    for sl in chunks(len(rows), chunk):
        ex = [fmt.example(dict(r, steps=[]), k, True) for r in rows[sl]]
        q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
        _, _, _, _, th = run_latents(model.transformer, q, qm, k, 0)
        out.append(torch.cat(th, 1))  # (b, k, d)
    return torch.cat(out, 0)


@torch.no_grad()
def swap_test(model, fmt, pairs, k=MAX_STAGE, chunk=50, gen=True):
    """For every thought j: patched base runs with the donor's thought j. Forced-choice outcomes
    (donor / base), overall and among pairs whose clean base and clean donor runs are both right;
    optionally greedy-generation outcomes (donor / base / other)."""
    bases, donors = [p[0] for p in pairs], [p[1] for p in pairs]
    th_donor = clean_thoughts(model, fmt, donors, k, chunk)
    ok_base = torch.tensor(accuracy_choice(model, fmt, bases, k, True, chunk=chunk))
    ok_donor = torch.tensor(accuracy_choice(model, fmt, donors, k, True, chunk=chunk))
    both = ok_base & ok_donor
    res = {"n_pairs": len(pairs), "n_both_correct": int(both.sum()), "per_thought": {}}
    for j in range(1, k + 1):
        to_donor = []
        for sl in chunks(len(pairs), chunk):
            sub = bases[sl]
            cands = [[answer_text(b, options(b)[0]), answer_text(b, options(d)[0])]
                     for b, d in zip(sub, donors[sl])]
            sc, _ = choice_scores(model, fmt, sub, cands, k, True, {j: th_donor[sl, j - 1:j]})
            to_donor += (sc[:, 1] > sc[:, 0]).tolist()
        t = torch.tensor(to_donor)
        r = {"isr_all": t.float().mean().item(),
             "isr": (t & both).sum().item() / max(int(both.sum()), 1),
             "donor_both_correct": int((t & both).sum())}
        if gen:
            ans = generate(model, fmt, bases, k, True, patch={j: th_donor[:, j - 1:j]}, chunk=chunk * 2)
            g = {"donor": 0, "base": 0, "other": 0}
            gb = dict(g)
            for i, (a, b, d) in enumerate(zip(ans, bases, donors)):
                o = ("donor" if a == answer_text(b, options(d)[0]) else
                     "base" if a == answer_text(b, options(b)[0]) else "other")
                g[o] += 1
                if both[i]:
                    gb[o] += 1
            r["gen"], r["gen_both_correct"] = g, gb
        res["per_thought"][str(j)] = r
    res["isr_any"] = max(v["isr"] for v in res["per_thought"].values())
    res["j_star"] = int(max(res["per_thought"], key=lambda j: res["per_thought"][j]["isr"]))
    return res


@torch.no_grad()
def identity_patch(model, fmt, rows, k=MAX_STAGE):
    """Patching every thought with its own value must leave the answer log-probabilities bitwise
    equal (same batch, same thoughts, so any difference is a bug in the patching path)."""
    device = next(model.parameters()).device
    ex = [fmt.example(dict(r, steps=[]), k, True) for r in rows]
    q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
    a, am = right_pad([x for _, x in ex], fmt.eos, device)
    base, th = token_ce(model, q, qm, a, am, k)
    ok = True
    for j in range(1, k + 1):
        ce, _ = token_ce(model, q, qm, a, am, k, {j: th[j - 1]})
        ok &= torch.equal(ce, base)
    return bool(ok)


@torch.no_grad()
def ablations(model, fmt, rows, k=MAX_STAGE, chunk=50):
    """Forced-choice accuracy with thought j replaced by its mean over the problems, for each j and
    for all thoughts at once."""
    th = clean_thoughts(model, fmt, rows, k, chunk)
    mean = th.mean(0, keepdim=True)  # (1, k, d)
    out = {}
    for j in range(1, k + 1):
        out[str(j)] = sum(accuracy_choice(model, fmt, rows, k, True, {j: mean[:, j - 1:j]}, chunk)) / len(rows)
    allp = {j: mean[:, j - 1:j] for j in range(1, k + 1)}
    out["all"] = sum(accuracy_choice(model, fmt, rows, k, True, allp, chunk)) / len(rows)
    return out


def entity_nodes(fmt, row):
    """Concept nodes scored by the first token of ' name', without nodes whose first token another
    concept node of the same problem shares; their token ids; and, for each hop j, masks of the
    frontier (exactly j hops from the person), the nodes reached within j hops, the gold path's j-th
    node ('correct next' in Rizvi-Martel et al.), the answer ('target'), and the other children of the
    path's (j-1)-th node ('wrong neighbours')."""
    sym = row["idx_to_symbol"]
    concepts = [n for n, s in enumerate(sym) if not s[0].isupper()]
    first = {n: fmt.enc(" " + sym[n])[0] for n in concepts}
    counts = {}
    for t in first.values():
        counts[t] = counts.get(t, 0) + 1
    nodes = [n for n in concepts if counts[first[n]] == 1]
    dist = distances(row, row["root"])
    path = [s.rstrip(".").split(" is a ")[-1] for s in row["steps"]]
    ix = {s: i for i, s in enumerate(sym)}
    chain = [row["root"]] + [ix[x] for x in path]  # the gold path, person first
    adj = adjacency(row)
    masks = {}
    for j in range(1, MAX_STAGE + 1):
        nxt = chain[j] if j < len(chain) else None
        wrong = set(adj[chain[j - 1]]) - {nxt} if j < len(chain) else set()
        masks[j] = (torch.tensor([dist.get(n, -1) == j for n in nodes], dtype=torch.bool),
                    torch.tensor([0 < dist.get(n, -1) <= j for n in nodes], dtype=torch.bool),
                    torch.tensor([n == nxt for n in nodes], dtype=torch.bool),
                    torch.tensor([n == row["target"] for n in nodes], dtype=torch.bool),
                    torch.tensor([n in wrong for n in nodes], dtype=torch.bool))
    return nodes, [first[n] for n in nodes], masks


GROUPS = ("frontier", "reached", "path", "target", "wrong")
KEYS = GROUPS + tuple("even_" + g for g in GROUPS)


def _add_shares(a, logits_nodes, masks):
    p = logits_nodes.float().softmax(-1).cpu()
    for g, m in zip(GROUPS, masks):
        a[g] += p[m].sum().item()
        a["even_" + g] += m.float().mean().item()
    a["n"] += 1


def _finish(a):
    for key in KEYS:
        a[key] /= max(a["n"], 1)
    return a


@torch.no_grad()
def readout(model, fmt, rows, k=MAX_STAGE, chunk=50):
    """What the LM head reads from thought j (a final hidden state), over the problem's concept nodes
    (entity_nodes). Per thought: mean share of that restricted distribution on the frontier, on nodes
    within j hops and on the gold path's j-th node; and the shares an even spread would give."""
    th = clean_thoughts(model, fmt, rows, k, chunk)
    acc = {str(j): dict({key: 0.0 for key in KEYS}, n=0) for j in range(1, k + 1)}
    for i, r in enumerate(rows):
        nodes, ids, masks = entity_nodes(fmt, r)
        if not nodes:
            continue
        logits = model.lm_head(th[i])[:, ids]  # (k, nodes)
        for j in range(1, k + 1):
            _add_shares(acc[str(j)], logits[j - 1], masks[j])
    return {j: _finish(a) for j, a in acc.items()}


@torch.no_grad()
def readout_layers(model, fmt, rows, k=MAX_STAGE, chunk=25):
    """Logit lens by layer over entities: at the position whose output becomes thought j, the hidden
    state after each layer (0 = embeddings), passed through the final layer norm (which the last layer
    already has) and the LM head, scored as in readout(). The last layer equals readout()."""
    device = next(model.parameters()).device
    body = model.transformer
    L = len(body.h)
    acc = {str(j): {str(l): dict({key: 0.0 for key in KEYS}, n=0) for l in range(L + 1)}
           for j in range(1, k + 1)}
    for sl in chunks(len(rows), chunk):
        sub = rows[sl]
        ex = [fmt.example(dict(r, steps=[]), k, True) for r in sub]
        q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
        mask = torch.cat([qm, qm.new_ones(qm.shape[0], k)], 1)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        n = q.shape[1]
        out = body(inputs_embeds=body.wte(q), attention_mask=mask[:, :n], position_ids=pos[:, :n],
                   use_cache=True, output_hidden_states=True)
        info = [entity_nodes(fmt, r) for r in sub]
        for j in range(1, k + 1):
            hs = [body.ln_f(h[:, -1]) for h in out.hidden_states[:-1]] + [out.hidden_states[-1][:, -1]]
            for l, h in enumerate(hs):
                logits = model.lm_head(h)
                for i, (nodes, ids, masks) in enumerate(info):
                    if nodes:
                        _add_shares(acc[str(j)][str(l)], logits[i, ids], masks[j])
            t = out.last_hidden_state[:, -1:, :]
            out = body(inputs_embeds=t, attention_mask=mask[:, :n + 1], position_ids=pos[:, n:n + 1],
                       past_key_values=out.past_key_values, use_cache=True, output_hidden_states=True)
            n += 1
    return {j: {l: _finish(a) for l, a in v.items()} for j, v in acc.items()}


@torch.no_grad()
def erase_all(model, fmt, rows, chunk=50):
    """Accuracy of a thought model with every thought removed, in two input formats: fed only the
    question ('question_only': no markers, the no-thought format) and with the markers but no thoughts
    ('markers_only': question <start> <end>, Coconut's input with its latent tokens deleted). Scored
    by greedy generation ('gen_*') and by the forced choice between the two options ('choice_*', the
    scoring of Rizvi-Martel et al.)."""
    out = {}
    for key, thoughts in (("question_only", False), ("markers_only", True)):
        ans = generate(model, fmt, rows, 0, thoughts, chunk=chunk * 2)
        out["gen_" + key] = sum(a == r["answer"] for a, r in zip(ans, rows)) / len(rows)
        out["choice_" + key] = sum(accuracy_choice(model, fmt, rows, 0, thoughts, chunk=chunk)) / len(rows)
    return out


def measure(model, fmt, schedule, rows, chunk=50, dry=False):
    """Every measure of the final model on the held-out problems, in fp32 with dropout off. dry: an
    off-grid dry run, which computes accuracy and the identity check only."""
    model.eval()
    thoughts = schedule != "nothought"
    k = MAX_STAGE if thoughts else 0
    rec = {}
    t0 = time.time()
    ans = generate(model, fmt, rows, k, thoughts, chunk=chunk * 2)
    correct = [a == r["answer"] for a, r in zip(ans, rows)]
    rec["n_heldout"] = len(rows)
    rec["acc_gen"] = sum(correct) / len(rows)
    rec["correct_gen"] = correct
    ok = accuracy_choice(model, fmt, rows, k, thoughts, chunk=chunk)
    rec["acc_choice"] = sum(ok) / len(rows)
    rec["correct_choice"] = ok
    pairs = swap_pairs(rows)
    partners = [b for a, b in pairs[0::2]]
    rec["acc_choice_partners"] = sum(accuracy_choice(model, fmt, partners, k, thoughts, chunk=chunk)) / len(partners)
    if thoughts:
        rec["identity_patch_ok"] = identity_patch(model, fmt, rows[:chunk])
        if not dry:
            rec["erase_all"] = erase_all(model, fmt, rows, chunk)
            rec["swap"] = swap_test(model, fmt, pairs, k, chunk)
            rec["ablations"] = ablations(model, fmt, rows, k, chunk)
            rec["readout"] = readout(model, fmt, rows, k, chunk)
            rec["readout_layers"] = readout_layers(model, fmt, rows, k)
    rec["measure_sec"] = time.time() - t0
    return rec


# ---------------------------------------------------------------------------------------- training

def shard_denominators(n_labels, batch=BATCH, shard=SHARD):
    """Per-row divisor so that summing ce_row / divisor over the batch gives the mean over shards of
    each shard's token mean (Coconut on 4 GPUs x 32 with DDP gradient averaging)."""
    n_shards = batch // shard
    out = []
    for s in range(n_shards):
        tot = sum(n_labels[s * shard:(s + 1) * shard])
        out += [tot * n_shards] * shard
    return out


def train_step(model, fmt, rows, k, thoughts, micro, amp, device, batch=BATCH, shard=SHARD):
    """One optimizer step's gradients (caller zeroes and steps). Returns the loss value."""
    ex = [fmt.example(r, k, thoughts) for r in rows]
    n_lab = [len(s) - 1 for _, s in ex]
    den = shard_denominators(n_lab, batch, shard)
    value = 0.0
    for s in range(0, len(rows), micro):
        sub = ex[s:s + micro]
        q, qm = left_pad([p for p, _ in sub], fmt.eos, device)
        a, am = right_pad([x for _, x in sub], fmt.eos, device)
        d = torch.tensor(den[s:s + micro], device=device, dtype=torch.float32)
        with amp():
            ce, _ = token_ce(model, q, qm, a, am, k)
            loss = (ce.sum(1) / d).sum()
        loss.backward()
        value += loss.item()
    return value


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       text=True).strip()
    except Exception:
        return None


def rng_state():
    st = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def lr_at(epoch, step, per_epoch, coconut_epochs, epochs):
    """Constant during Coconut's epochs; then linear decay over the extra epochs, reaching 0 after the
    last step (the multiplier of extra step t of T is (T - t) / T)."""
    if epoch < coconut_epochs:
        return LR
    T = (epochs - coconut_epochs) * per_epoch
    t = (epoch - coconut_epochs) * per_epoch + step
    return LR * (T - t) / T


def train(arm, seed, root, data, tok, model_dir=None, config=None, model_root=None, micro=32,
          precision="bf16", device="cuda", epochs=TOTAL_EPOCHS, coconut_epochs=EPOCHS, batch=BATCH,
          shard=SHARD, steps_per_epoch=None, chunk=50, dry=False, log=print):
    """Trains one run (resuming from its checkpoint at an epoch boundary if there is one), measures
    the final model and writes the record. `data` = (train, valid, test) rows. After Coconut's epochs
    the held-out accuracy is recorded (for thought models also with every thought removed), then
    training continues for the extra epochs. dry: an off-grid dry run; it records accuracy, the
    identity check and timing only, never a use measure."""
    cfg = ARMS[arm]
    train_rows, valid_rows, test_rows = data
    held = heldout(valid_rows, test_rows)
    model_root = model_root or os.path.join(root, "models")
    os.makedirs(os.path.join(root, arm), exist_ok=True)
    os.makedirs(os.path.join(model_root, arm), exist_ok=True)
    name = f"{arm}_s{seed}"
    ckpt = os.path.join(model_root, arm, name + ".ckpt.pt")
    final = os.path.join(model_root, arm, name + ".final.pt")
    rec_path = os.path.join(root, arm, name + ".json")
    if os.path.exists(rec_path):
        log(f"{rec_path} exists; nothing to do")
        return json.load(open(rec_path))
    start_state = os.path.join(model_root, "PB", f"PB_s{seed}.final.pt") if cfg["init"] == "PB" else None
    model = build_model(cfg["init"], seed, tok, model_dir, config, start_state).to(device)
    fmt = Fmt(tok)
    thoughts = cfg["schedule"] != "nothought"
    if precision == "bf16":
        amp = lambda: torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16)  # noqa: E731
    else:
        amp = lambda: torch.autocast(device_type=device.split(":")[0], enabled=False)  # noqa: E731
    per_epoch = steps_per_epoch or len(train_rows) // batch
    state = {"epoch": 0, "losses": [], "valid": [], "events": [], "resumed_at_epoch": [], "sec_train": 0.0,
             "at_coconut_end": None}
    torch.manual_seed(seed)
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        set_rng_state(ck["rng"])
        state = ck["state"]
        state["resumed_at_epoch"].append(state["epoch"])
        log(f"resumed {name} at epoch {state['epoch']}")
    model.train()
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)  # reset every epoch, as Coconut
        k = n_latent(cfg["schedule"], epoch)
        order = epoch_order(seed, epoch, len(train_rows))
        for b in range(per_epoch):
            rows = [train_rows[i] for i in order[b * batch:(b + 1) * batch]]
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    v = train_step(model, fmt, rows, k, thoughts, micro, amp, device, batch, shard)
                    break
                except torch.OutOfMemoryError:
                    assert micro > 1
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro //= 2
                    state["events"].append({"epoch": epoch, "step": b, "event": f"out of memory; micro-batch {micro}"})
                    log(state["events"][-1])
            assert v == v, f"NaN loss at epoch {epoch} step {b}"
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch, b, per_epoch, coconut_epochs, epochs)
            opt.step()
            state["losses"].append(round(v, 5))
        state["sec_train"] += time.time() - t0
        if (epoch + 1) % EVAL_EVERY == 0 or epoch + 1 == epochs:
            model.eval()
            ans = generate(model, fmt, valid_rows, k, thoughts, chunk=chunk * 2)
            acc = sum(a == r["answer"] for a, r in zip(ans, valid_rows)) / len(valid_rows)
            state["valid"].append({"epoch": epoch + 1, "k": k, "acc_gen": acc})
            model.train()
        if epoch + 1 == coconut_epochs:
            model.eval()
            with torch.autocast(device_type=device.split(":")[0], enabled=False):
                kk = MAX_STAGE if thoughts else 0
                ans = generate(model, fmt, held, kk, thoughts, chunk=chunk * 2)
                at = {"epoch": epoch + 1,
                      "acc_gen": sum(a == r["answer"] for a, r in zip(ans, held)) / len(held),
                      "acc_choice": sum(accuracy_choice(model, fmt, held, kk, thoughts, chunk=chunk)) / len(held)}
                if thoughts and not dry:
                    at["erase_all"] = erase_all(model, fmt, held, chunk)
            state["at_coconut_end"] = at
            model.train()
        state["epoch"] = epoch + 1
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "rng": rng_state(), "state": state}, tmp)
        os.replace(tmp, ckpt)
        log(f"{name} epoch {epoch + 1}/{epochs} k={k} loss={sum(state['losses'][-per_epoch:]) / per_epoch:.4f} "
            f"sec={time.time() - t0:.0f}" + (f" valid={state['valid'][-1]['acc_gen']:.3f}"
                                             if state["valid"] and state["valid"][-1]["epoch"] == epoch + 1 else ""))
    torch.save(model.state_dict(), final)
    rec = {"arm": arm, "seed": seed, "init": cfg["init"], "schedule": cfg["schedule"], "epochs": epochs,
           "coconut_epochs": coconut_epochs, "steps_per_epoch": per_epoch, "micro_batch_final": micro, "precision_train": precision,
           "start_state": start_state, "commit": git_commit(), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "job": os.environ.get("SLURM_JOB_ID"), "train": state}
    with torch.autocast(device_type=device.split(":")[0], enabled=False):
        rec.update(measure(model, fmt, cfg["schedule"], held, chunk, dry=dry))
    if dry:
        rec["dry_run"] = True
    try:
        import transformers
        rec["transformers"] = transformers.__version__
    except ImportError:
        pass
    tmp = rec_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, rec_path)
    os.remove(ckpt)
    log(f"{name} done: acc_gen={rec['acc_gen']:.3f}")
    return rec


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--data_dir", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=sorted(ARMS))
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--root", default="results_r11")
    t.add_argument("--data_dir", required=True)
    t.add_argument("--model_dir", required=True, help="local copy of openai-community/gpt2")
    t.add_argument("--model_root", default=None, help="where checkpoints and final weights go")
    t.add_argument("--micro_batch", type=int, default=32)
    t.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    t.add_argument("--dry", action="store_true", help="off-grid dry run (seeds 990-999): keeps no use measure")
    a = p.parse_args()
    if a.cmd == "fetch":
        fetch(a.data_dir)
        return
    if a.dry:
        assert 990 <= a.seed <= 999, "dry runs use off-grid seeds 990-999"
    else:
        assert a.seed in SEEDS, "seed not in the R11 grid"
    assert SHARD % a.micro_batch == 0
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = GPT2TokenizerFast.from_pretrained(a.model_dir)
    data = tuple(load_split(a.data_dir, s) for s in ("train", "valid", "test"))
    train(a.arm, a.seed, a.root, data, tok, model_dir=a.model_dir, model_root=a.model_root,
          micro=a.micro_batch, precision=a.precision, device="cuda", dry=a.dry,
          log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
