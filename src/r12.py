"""Round 12 (PREREG_R12.md): can training history alone make GPT-2 use its thoughts?

GPT-2 small, pretrained, on the task of r12_data.py (no answer is possible without reading who is asked
about). Every arm trains for 65 epochs of 140 steps on the same fresh problems, and differs only in phase 1:

  F  phase 1 (epochs 0-44): Coconut's curriculum, stage k = min(epoch // 5, 5): the first k written steps
     are replaced by k thoughts. From stage 1 on, the name, everything after it and <start> are hidden
     from every later position (thoughts 2-5, <end>, the written steps, the answer). <start> itself sees
     them, and its output is thought 1, so the name can reach the answer only through the thoughts.
  O  phase 1: the same, nothing hidden (Coconut as published).
  D  phase 1: the first k written steps are removed and nothing replaces them; no thoughts.
  All  phase 2 (epochs 45-64): 5 thoughts, no written step, nothing hidden; the learning rate is constant
     for 10 epochs and then decays linearly to 0 over 10.

Layout:  facts, Between A and B, which one is | name?\\n <start> | thoughts | <end> steps ### answer <eos>
The optimiser, the loss weighting (mean over 4 blocks of 32), checkpoints and precision are round 11's.
The block is an attention mask over cached positions, so the weights onto hidden positions are exactly 0.

Usage: python src/r12.py --arm F --seed 1200 --level A --root results_r12 --model_dir GPT2 --model_root M [--dry]
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r12_data as D  # noqa: E402
from r11_coconut import (BATCH, END, LR, SHARD, START, WD, build_model, chunks, git_commit, left_pad, lr_at,  # noqa: E402
                         right_pad, rng_state, set_rng_state, shard_denominators)

T = 5                                            # thoughts at the last stage
EPOCHS_PER_STAGE, PHASE1, PHASE2_CONST, PHASE2_DECAY = 5, 45, 10, 10
TOTAL = PHASE1 + PHASE2_CONST + PHASE2_DECAY
N_GRAPHS = 8960                                  # new graphs per epoch, each asked about both people
HELD_SEED, N_HELD, LONG_SEED, N_LONG = 7, 1000, 8, 250
PROBE_EVERY, N_PROBE = 2, 250                    # phase 2: a small swap test every 2 epochs
SEEDS, PILOT_SEED = list(range(1200, 1210)), {"A": 995, "B": 996}
ARMS = ("F", "O", "D")
MAX_NEW = 110
MIN_ENTRY = 100                                  # pairs needed for one entry of the node swap


# --------------------------------------------------------------------------------- data and schedule

def epoch_questions(seed, epoch, n_graphs, level):
    """The epoch's fresh questions, twins separated by a shuffle. The same in every arm."""
    _, qs = D.dataset(seed * 100003 + epoch, n_graphs, level)
    random.Random(seed * 100003 + epoch + 1).shuffle(qs)
    return qs


def plan(arm, epoch, phase1=PHASE1, per_stage=EPOCHS_PER_STAGE):
    """(number of thoughts, written steps skipped, name hidden?) in this epoch."""
    if epoch >= phase1:
        return T, T, False
    k = min(epoch // per_stage, T)
    return (0, k, False) if arm == "D" else (k, k, arm == "F" and k >= 1)


class Fmt:
    def __init__(self, tok):
        self.tok, self.eos = tok, tok.eos_token_id
        self.start, self.end = tok.convert_tokens_to_ids([START, END])
        sizes = {len(self.enc(f" {n}?\n")) for n in D.PEOPLE}
        assert len(sizes) == 1, "names must all have the same number of tokens"
        self.n_hidden = sizes.pop() + 1              # the name, '?', newline, and <start>

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def example(self, q, skip, answer=None):
        ans = q["answer"] if answer is None else answer
        steps = [t for s in q["steps"][skip:] for t in self.enc(s + "\n")]
        return (self.enc(q["visible"]) + self.enc(q["asked"]) + [self.start],
                [self.end] + steps + self.enc("### " + ans) + [self.eos])

    def extract(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True).split("#")[-1].strip()


# -------------------------------------------------------------------------------------------- model

def run_latents(body, q, qm, k, n_after, hide=0, patch=None):
    """Prompt pass, then k passes that feed the last hidden state back. hide: the last `hide` prompt
    positions are masked out for every later position (an int, or one int per row, added for
    explore_forced.py). patch: {j: tensor} replaces thought j."""
    n = q.shape[1]
    pos = (torch.cat([qm, qm.new_ones(qm.shape[0], k + n_after)], 1).cumsum(1) - 1).clamp(min=0)
    later = qm.clone()
    if torch.is_tensor(hide):
        later = later * (torch.arange(n, device=q.device)[None] < n - hide[:, None])
    elif hide:
        later[:, n - hide:] = 0
    mask = torch.cat([later, qm.new_ones(qm.shape[0], k + n_after)], 1)
    out = body(inputs_embeds=body.wte(q), attention_mask=qm, position_ids=pos[:, :n], use_cache=True)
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


def token_ce(model, q, qm, a, am, k, hide=0, patch=None):
    body = model.transformer
    out, mask, pos, n, thoughts = run_latents(body, q, qm, k, a.shape[1], hide, patch)
    out = body(inputs_embeds=body.wte(a), attention_mask=mask, position_ids=pos[:, n:],
               past_key_values=out.past_key_values, use_cache=False)
    logits = model.lm_head(out.last_hidden_state[:, :-1]).float()
    labels = a[:, 1:].masked_fill(am[:, 1:] == 0, -100)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none")
    return ce.view(a.shape[0], -1), thoughts


def train_step(model, fmt, qs, k, skip, hidden, micro, amp, device, batch=BATCH, shard=SHARD):
    ex = [fmt.example(q, skip) for q in qs]
    den = shard_denominators([len(s) - 1 for _, s in ex], batch, shard)
    value = 0.0
    for s in range(0, len(qs), micro):
        sub = ex[s:s + micro]
        q, qm = left_pad([p for p, _ in sub], fmt.eos, device)
        a, am = right_pad([x for _, x in sub], fmt.eos, device)
        d = torch.tensor(den[s:s + micro], device=device, dtype=torch.float32)
        with amp():
            ce, _ = token_ce(model, q, qm, a, am, k, fmt.n_hidden if hidden else 0)
            loss = (ce.sum(1) / d).sum()
        loss.backward()
        value += loss.item()
    return value


# ----------------------------------------------------------------------------------------- measures

@torch.no_grad()
def generate(model, fmt, qs, k, skip, hidden=False, max_new=MAX_NEW, chunk=100):
    """Greedy decoding from <end>; the extracted answers."""
    device, body, outs = next(model.parameters()).device, model.transformer, []
    for sl in chunks(len(qs), chunk):
        ex = [fmt.example(q, skip) for q in qs[sl]]
        q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
        out, mask, pos, n, _ = run_latents(body, q, qm, k, max_new + 1, fmt.n_hidden if hidden else 0)
        nxt = torch.full((len(ex), 1), fmt.end, device=device)
        past, toks, done = out.past_key_values, [], torch.zeros(len(ex), dtype=torch.bool, device=device)
        for _ in range(max_new):
            o = body(inputs_embeds=body.wte(nxt), attention_mask=mask[:, :n + 1], position_ids=pos[:, n:n + 1],
                     past_key_values=past, use_cache=True)
            past, n = o.past_key_values, n + 1
            nxt = model.lm_head(o.last_hidden_state[:, -1:]).argmax(-1).masked_fill(done[:, None], fmt.eos)
            toks.append(nxt)
            done |= nxt[:, 0] == fmt.eos
            if done.all():
                break
        for g in torch.cat(toks, 1).tolist():
            outs.append(fmt.extract(g[:g.index(fmt.eos)] if fmt.eos in g else g))
    return outs


def accuracy(model, fmt, qs, k, skip, hidden=False):
    return sum(a == q["answer"] for a, q in zip(generate(model, fmt, qs, k, skip, hidden), qs)) / len(qs)


@torch.no_grad()
def right(model, fmt, qs, k=T, hidden=False, patch=None, chunk=100):
    """Forced choice between the two options with no written steps: is the right one preferred?"""
    device, out = next(model.parameters()).device, []
    for sl in chunks(len(qs), chunk):
        sub = qs[sl]
        ex = [fmt.example(q, T, c) for q in sub for c in (q["answer"], q["wrong"])]
        q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
        a, am = right_pad([s for _, s in ex], fmt.eos, device)
        pt = None if patch is None else {j: (v[sl].repeat_interleave(2, 0) if v.shape[0] > 1 else v)
                                         for j, v in patch.items()}
        ce, _ = token_ce(model, q, qm, a, am, k, fmt.n_hidden if hidden else 0, pt)
        s = -ce.sum(1).view(len(sub), 2)
        out += (s[:, 0] > s[:, 1]).tolist()
    return torch.tensor(out, dtype=torch.bool)


@torch.no_grad()
def thoughts_of(model, fmt, qs, k=T, hidden=False, chunk=100):
    device, out = next(model.parameters()).device, []
    for sl in chunks(len(qs), chunk):
        q, qm = left_pad([fmt.example(x, T)[0] for x in qs[sl]], fmt.eos, device)
        out.append(torch.cat(run_latents(model.transformer, q, qm, k, 0, fmt.n_hidden if hidden else 0)[4], 1))
    return torch.cat(out, 0)


def twins(x):
    """Reorders a tensor or list over questions 2i, 2i+1 so that each entry is its twin's."""
    ix = [i ^ 1 for i in range(len(x))]
    return x[ix] if torch.is_tensor(x) else [x[i] for i in ix]


def swap_test(model, fmt, qs, hidden=False):
    """Each question with thought j taken from its twin. ISR_j: share of pairs, both clean runs right,
    in which the twin's answer (this question's wrong option) wins."""
    ok = right(model, fmt, qs, hidden=hidden)
    both, th = ok & twins(ok), twins(thoughts_of(model, fmt, qs, hidden=hidden))
    n, res = int(both.sum()), {}
    for j in range(1, T + 1):
        flipped = ~right(model, fmt, qs, hidden=hidden, patch={j: th[:, j - 1:j]})
        res[str(j)] = int((flipped & both).sum()) / max(n, 1)
    return {"n_pairs": len(qs), "n_both_correct": n, "isr": res, "isr_any": max(res.values()),
            "j_star": int(max(res, key=res.get))}


def node_swap(model, fmt, gs, qs):
    """Thought t taken from the same question about the graph with the two paths' j-th labels exchanged.
    Both runs have the same answer; the other option wins only if the thought is read as the donor's
    j-th node and the search continues from it in the base graph. `control`: labels of two nodes off
    both paths are exchanged instead."""
    ok, res = right(model, fmt, qs), {}
    rng = random.Random(HELD_SEED)
    for j in ["control"] + list(range(1, T)):
        ix = [i for i in range(len(gs)) if j == "control" or gs[i]["hops"] > j]
        if not ix:
            continue
        donors = [D.question(g, p) for g in (D.control_donor(gs[i], rng) if j == "control"
                                             else D.node_swap_donor(gs[i], j) for i in ix) for p in (0, 1)]
        base = [qs[2 * i + p] for i in ix for p in (0, 1)]
        both = ok[[2 * i + p for i in ix for p in (0, 1)]] & right(model, fmt, donors)
        th, n = thoughts_of(model, fmt, donors), int(both.sum())
        res[str(j)] = {"n": n, "rate": {
            str(t): int((~right(model, fmt, base, patch={t: th[:, t - 1:t]}) & both).sum()) / max(n, 1)
            for t in range(1, T + 1)}}
    entries = {(j, t): r for j, v in res.items() if j != "control" and v["n"] >= MIN_ENTRY
               for t, r in v["rate"].items()}
    best = max(entries, key=entries.get) if entries else None
    return {"by_node": res, "score": entries[best] if best else None,
            "best": {"node": int(best[0]), "thought": int(best[1])} if best else None}


@torch.no_grad()
def identity_patch(model, fmt, qs, hidden=False):
    device = next(model.parameters()).device
    ex = [fmt.example(q, T) for q in qs]
    q, qm = left_pad([p for p, _ in ex], fmt.eos, device)
    a, am = right_pad([s for _, s in ex], fmt.eos, device)
    h = fmt.n_hidden if hidden else 0
    base, th = token_ce(model, q, qm, a, am, T, h)
    return all(torch.equal(base, token_ce(model, q, qm, a, am, T, h, {j: th[j - 1]})[0]) for j in range(1, T + 1))


@torch.no_grad()
def readout(model, fmt, gs, qs):
    """LM head on each thought, over the problem's concept nodes whose first token is unique: mean share
    on the asked person's j-th path node, on the answer, and on the other option."""
    th, acc = thoughts_of(model, fmt, qs), {str(j): {"path": 0.0, "answer": 0.0, "wrong": 0.0, "even": 0.0}
                                            for j in range(1, T + 1)}
    for i, q in enumerate(qs):
        g = gs[i // 2]
        first = [fmt.enc(" " + n)[0] for n in g["names"][2:]]
        nodes = [m + 2 for m, f in enumerate(first) if first.count(f) == 1]
        p = model.lm_head(th[i])[:, [first[m - 2] for m in nodes]].float().softmax(-1).cpu()
        path = g["paths"][q["person"]]
        for j in range(1, T + 1):
            for key, m in (("path", path[j] if j < len(path) else None), ("answer", path[-1]),
                           ("wrong", g["paths"][1 - q["person"]][-1])):
                if m in nodes:
                    acc[str(j)][key] += p[j - 1, nodes.index(m)].item() / len(qs)
            acc[str(j)]["even"] += 1 / len(nodes) / len(qs)
    return acc


def measure(model, fmt, level, dry=False, n_held=N_HELD, n_long=N_LONG):
    """Every measure of the final model, nothing hidden, in fp32."""
    model.eval()
    t0 = time.time()
    gs, qs = D.dataset(HELD_SEED, n_held, level)
    gen = [a == q["answer"] for a, q in zip(generate(model, fmt, qs, T, T), qs)]
    ok = right(model, fmt, qs)
    rec = {"n_heldout": len(qs), "acc_gen": sum(gen) / len(qs), "acc_choice": ok.float().mean().item(),
           "both_twins_right": sum(a and b for a, b in zip(gen[0::2], gen[1::2])) / len(gs),
           "correct_gen": gen, "identity_patch_ok": identity_patch(model, fmt, qs[:50])}
    if not dry:
        rec["swap"] = swap_test(model, fmt, qs)
        rec["removed"] = {"gen": accuracy(model, fmt, qs, 0, T), "choice": right(model, fmt, qs, k=0).float().mean().item()}
        mean = thoughts_of(model, fmt, qs).mean(0, keepdim=True)
        rec["ablations"] = {str(j): right(model, fmt, qs, patch={j: mean[:, j - 1:j]}).float().mean().item()
                            for j in range(1, T + 1)}
        rec["ablations"]["all"] = right(model, fmt, qs, patch={j: mean[:, j - 1:j] for j in range(1, T + 1)}
                                        ).float().mean().item()
        rec["node_swap"] = node_swap(model, fmt, gs, qs)
        rec["readout"] = readout(model, fmt, gs, qs)
        rec["longer"] = {str(h): accuracy(model, fmt, D.dataset(LONG_SEED + h, n_long, level, h)[1], T, T) for h in (6, 7)}
    rec["measure_sec"] = time.time() - t0
    return rec


# ----------------------------------------------------------------------------------------- training

def probe(model, fmt, arm, epoch, level, dry, sizes, end_phase1):
    """Accuracy in the format trained in this epoch and, unless dry, a small open swap test. At the end of
    phase 1 also the accuracy with 5 thoughts and nothing hidden (D has never seen that format)."""
    k, skip, hidden = plan(arm, epoch, sizes["phase1"], sizes["per_stage"])
    _, qs = D.dataset(HELD_SEED, sizes["n_probe"], level)
    out = {"epoch": epoch + 1, "k": k, "hidden": hidden, "acc_gen": accuracy(model, fmt, qs, k, skip, hidden)}
    if end_phase1:
        out["acc_gen_open"] = accuracy(model, fmt, qs, T, T)
    if not dry and (end_phase1 or epoch >= sizes["phase1"]):
        s = swap_test(model, fmt, qs)
        out["swap"] = {x: s[x] for x in ("n_both_correct", "isr", "isr_any")}
    return out


SIZES = {"phase1": PHASE1, "per_stage": EPOCHS_PER_STAGE, "const": PHASE2_CONST, "decay": PHASE2_DECAY,
         "n_graphs": N_GRAPHS, "n_probe": N_PROBE, "n_held": N_HELD, "n_long": N_LONG}


def train(arm, seed, level, root, tok, model_dir=None, config=None, model_root=None, micro=32, precision="bf16",
          device="cuda", batch=BATCH, shard=SHARD, sizes=None, dry=False, log=print):
    """One run; resumes from its last finished epoch. dry: a pilot, which keeps no use measure."""
    sz = dict(SIZES, **(sizes or {}))
    constant, total = sz["phase1"] + sz["const"], sz["phase1"] + sz["const"] + sz["decay"]
    model_root = model_root or os.path.join(root, "models")
    os.makedirs(os.path.join(root, arm), exist_ok=True)
    os.makedirs(os.path.join(model_root, arm), exist_ok=True)
    name = f"{arm}_s{seed}"
    ckpt, final, rec_path = (os.path.join(model_root, arm, name + ".ckpt.pt"),
                             os.path.join(model_root, arm, name + ".final.pt"), os.path.join(root, arm, name + ".json"))
    if os.path.exists(rec_path):
        log(f"{name}: record exists; nothing to do")
        with open(rec_path) as f:
            return json.load(f)
    model = build_model("pretrained", seed, tok, model_dir, config).to(device)
    fmt, kind = Fmt(tok), device.split(":")[0]
    amp = ((lambda: torch.autocast(kind, dtype=torch.bfloat16)) if precision == "bf16"
           else (lambda: torch.autocast(kind, enabled=False)))
    per_epoch = 2 * sz["n_graphs"] // batch
    state = {"epoch": 0, "losses": [], "probes": [], "events": [], "resumed_at_epoch": [], "sec_train": 0.0}
    torch.manual_seed(seed)
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert (ck["level"], ck["sizes"]) == (level, sz), "checkpoint from another configuration"
        model.load_state_dict(ck["model"])
        set_rng_state(ck["rng"])
        state = ck["state"]
        state["resumed_at_epoch"].append(state["epoch"])
        log(f"{name}: resumed at epoch {state['epoch']}")
    for epoch in range(state["epoch"], total):
        t0 = time.time()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        k, skip, hidden = plan(arm, epoch, sz["phase1"], sz["per_stage"])
        qs = epoch_questions(seed, epoch, sz["n_graphs"], level)
        for b in range(per_epoch):
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    v = train_step(model, fmt, qs[b * batch:(b + 1) * batch], k, skip, hidden, micro, amp, device, batch, shard)
                    break
                except torch.OutOfMemoryError:
                    assert micro > 1
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro //= 2
                    state["events"].append({"epoch": epoch, "step": b, "event": f"out of memory; micro-batch {micro}"})
            assert v == v, f"NaN loss at epoch {epoch} step {b}"
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch, b, per_epoch, constant, total)
            opt.step()
            state["losses"].append(round(v, 5))
        state["sec_train"] += time.time() - t0
        e = epoch + 1
        if e == sz["phase1"] or (e < sz["phase1"] and e % sz["per_stage"] == 0) or \
                (e > sz["phase1"] and (e - sz["phase1"]) % PROBE_EVERY == 0):
            model.eval()
            state["probes"].append(probe(model, fmt, arm, epoch, level, dry, sz, e == sz["phase1"]))
        state["epoch"] = e
        torch.save({"model": model.state_dict(), "rng": rng_state(), "state": state, "level": level, "sizes": sz}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        last = state["probes"][-1] if state["probes"] and state["probes"][-1]["epoch"] == e else None
        log(f"{name} epoch {e}/{total} k={k} hidden={hidden} loss={sum(state['losses'][-per_epoch:]) / per_epoch:.4f} "
            f"sec={time.time() - t0:.0f}" + (f" acc={last['acc_gen']:.3f}" if last else ""))
    torch.save(model.state_dict(), final)
    import transformers
    rec = {"round": 12, "arm": arm, "seed": seed, "level": level, "dry_run": dry, "sizes": sz, "steps_per_epoch": per_epoch,
           "micro_batch_final": micro, "precision_train": precision, "commit": git_commit(), "torch": torch.__version__,
           "transformers": transformers.__version__, "job": os.environ.get("SLURM_JOB_ID"),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "train": state}
    rec.update(measure(model, fmt, level, dry, sz["n_held"], sz["n_long"]))
    with open(rec_path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(rec_path + ".tmp", rec_path)
    os.remove(ckpt)
    log(f"{name} done: acc_gen={rec['acc_gen']:.3f}")
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--level", required=True, choices=sorted(D.LEVELS))
    p.add_argument("--root", required=True)
    p.add_argument("--model_dir", required=True, help="local copy of openai-community/gpt2")
    p.add_argument("--model_root", required=True)
    p.add_argument("--micro_batch", type=int, default=32)
    p.add_argument("--dry", action="store_true", help="a pilot: keeps no use measure")
    a = p.parse_args()
    assert a.seed == PILOT_SEED[a.level] if a.dry else a.seed in SEEDS, "seed not allowed for this kind of run"
    assert SHARD % a.micro_batch == 0
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    train(a.arm, a.seed, a.level, a.root, GPT2TokenizerFast.from_pretrained(a.model_dir), model_dir=a.model_dir,
          model_root=a.model_root, micro=a.micro_batch, dry=a.dry,
          log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
