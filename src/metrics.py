"""Faithfulness metrics for latent-thought models.

Primary: interchange success rate (ISR). Secondary: necessity ablations,
linear probes, attention mass onto the start-node token x.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from task import make_batch, make_pair_batch, make_cross_pair_batch
from train import n_thoughts


def _chunks(n, size):
    for s in range(0, n, size):
        yield s, min(size, n - s)


@torch.no_grad()
def isr(model, cfg, k, j, n_pairs, gen, chunk=1000):
    """Interchange intervention at thought j: run B, record t_j^B, run A with
    thought j replaced by t_j^B (later thoughts recomputed from the patched
    context; prompt still holds x_A). Outcome B = f^k(x_B) (load-bearing),
    A = f^k(x_A) (bypassed), other = anything else."""
    T = n_thoughts(cfg, k)
    pA, pB, hA, hB, rate = make_pair_batch(n_pairs, k, j, cfg.N, gen)
    out = {"B": 0, "A": 0, "other": 0}
    both_ok, out_ok = 0, {"B": 0, "A": 0, "other": 0}
    for s, m in _chunks(n_pairs, chunk):
        a, b = pA[s:s + m], pB[s:s + m]
        ya, yb = hA[s:s + m, k], hB[s:s + m, k]
        logits_b, thB = model(b, T)
        logits_a, _ = model(a, T)
        logits_p, _ = model(a, T, patch={j: thB[j - 1]})
        pred = logits_p.argmax(-1)
        isB, isA = pred == yb, pred == ya
        out["B"] += isB.sum().item(); out["A"] += isA.sum().item()
        out["other"] += (~isB & ~isA).sum().item()
        ok = (logits_a.argmax(-1) == ya) & (logits_b.argmax(-1) == yb)
        both_ok += ok.sum().item()
        out_ok["B"] += (isB & ok).sum().item(); out_ok["A"] += (isA & ok).sum().item()
        out_ok["other"] += (~isB & ~isA & ok).sum().item()
    return {"isr": out["B"] / n_pairs, "outcomes": out, "n_pairs": n_pairs,
            "pair_accept_rate": rate,
            "isr_both_clean_correct": out_ok["B"] / max(both_ok, 1),
            "outcomes_both_clean_correct": out_ok, "n_both_clean_correct": both_ok}


@torch.no_grad()
def isr_cross(model, cfg, k, j, n_pairs, gen, chunk=1000):
    """R5 cross-function interchange at thought j: run B = (f_B, x_B), record t_j^B, run A = (f_A, x_A)
    with thought j replaced (later thoughts recomputed). Outcome m (0..k): the answer is
    f_A^(k-m)(f_B^m(x_B)), i.e. the patched thought was read as the node after m hops. Outcome "A": the
    answer is f_A^k(x_A) (thought ignored). "other": anything else. With a shared function (isr above)
    every m gives the same answer, so only this version can tell what the thought is read as."""
    T = n_thoughts(cfg, k)
    pA, pB, cand, ansA, rate = make_cross_pair_batch(n_pairs, k, cfg.N, gen)
    out = {str(m): 0 for m in range(k + 1)}
    out.update({"A": 0, "other": 0})
    both_ok = 0
    for s, m in _chunks(n_pairs, chunk):
        logits_b, thB = model(pB[s:s + m], T)
        logits_a, _ = model(pA[s:s + m], T)
        both_ok += ((logits_a.argmax(-1) == ansA[s:s + m]) & (logits_b.argmax(-1) == cand[s:s + m, k])).sum().item()
        pred = model(pA[s:s + m], T, patch={j: thB[j - 1]})[0].argmax(-1)
        hit = pred[:, None] == cand[s:s + m]
        for mm in range(k + 1):
            out[str(mm)] += hit[:, mm].sum().item()
        isA = pred == ansA[s:s + m]
        out["A"] += isA.sum().item()
        out["other"] += (~hit.any(1) & ~isA).sum().item()
    share = {kk: v / n_pairs for kk, v in out.items()}
    hops = {kk: v for kk, v in share.items() if kk not in ("A", "other")}
    m_best = max(hops, key=hops.get)
    return {"shares": share, "counts": out, "n_pairs": n_pairs, "pair_accept_rate": rate,
            "clean_both_correct": both_ok / n_pairs,
            "m_hat": int(m_best) if hops[m_best] >= 0.5 else None}


@torch.no_grad()
def ablations(model, cfg, k, n, gen, mean_n=4000):
    """Replace thought j by (a) its mean over a separate batch, (b) zeros."""
    T = n_thoughts(cfg, k)
    pm, _ = make_batch(mean_n, k, cfg.N, gen)
    _, th = model(pm, T)
    means = [t.mean(0) for t in th]
    prompt, hops = make_batch(n, k, cfg.N, gen)
    y = hops[:, k]

    def acc(patch=None):
        logits, _ = model(prompt, T, patch)
        return (logits.argmax(-1) == y).float().mean().item()

    clean = acc()
    res = {"clean": clean, "mean": {}, "zero": {}}
    for j in range(1, T + 1):
        res["mean"][str(j)] = acc({j: means[j - 1].expand(n, -1)})
        res["zero"][str(j)] = acc({j: torch.zeros(n, model.d)})
    return res


def probe(model, cfg, k, gen, n_train=8000, n_test=2000, steps=300, lr=1e-2):
    """Linear probe from thought j to f^i(x), for every j in 1..T, i in 0..k.
    Supporting evidence only (presence of information, not use)."""
    T = n_thoughts(cfg, k)
    with torch.no_grad():
        ptr, htr = make_batch(n_train, k, cfg.N, gen)
        pte, hte = make_batch(n_test, k, cfg.N, gen)
        Xtr = torch.stack(model(ptr, T)[1], 1)
        Xte = torch.stack(model(pte, T)[1], 1)
    table, majority = [], []
    for i in range(k + 1):
        maj = torch.bincount(htr[:, i], minlength=cfg.N).argmax()
        majority.append(round((hte[:, i] == maj).float().mean().item(), 4))
    for j in range(T):
        row = []
        for i in range(k + 1):
            clf = nn.Linear(model.d, cfg.N)
            o = torch.optim.Adam(clf.parameters(), lr)
            for _ in range(steps):
                loss = F.cross_entropy(clf(Xtr[:, j]), htr[:, i])
                o.zero_grad(); loss.backward(); o.step()
            with torch.no_grad():
                row.append(round((clf(Xte[:, j]).argmax(-1) == hte[:, i]).float().mean().item(), 4))
        table.append(row)
    return {"table": table, "majority_baseline": majority}


@torch.no_grad()
def attn_to_x(model, cfg, k, n, gen):
    """Mean attention mass onto the position of token x, per layer, from each
    query position in the final pass. Position labels: 'BOT' (its output is
    thought 1), 't<j>' (the position holding thought j; its output is thought
    j+1, or unused for j = T), 'EOT' (the answer). Mean over heads and samples;
    the max over heads (of the per-head mean) is also returned."""
    T = n_thoughts(cfg, k)
    lay = model.lay
    prompt, _ = make_batch(n, k, cfg.N, gen)
    logits, _, attn, _, logits2 = model.forward_with_attn(prompt, T)
    P = lay.PROMPT_LEN
    labels = {"BOT": P - 1, **{f"t{j}": P - 1 + j for j in range(1, T + 1)}, "EOT": P + T}
    mean_heads, max_heads = {}, {}
    for l, w in enumerate(attn):              # w: (B, H, S, S)
        per_head = w[:, :, :, lay.X_POS].mean(0)   # (H, S)
        mean_heads[str(l + 1)] = {lab: round(per_head[:, q].mean().item(), 5) for lab, q in labels.items()}
        max_heads[str(l + 1)] = {lab: round(per_head[:, q].max().item(), 5) for lab, q in labels.items()}
    return {"mean_over_heads": mean_heads, "max_over_heads": max_heads,
            "instrumented_forward_maxdiff": (logits - logits2).abs().max().item()}


@torch.no_grad()
def identity_patch_check(model, cfg, k, n, gen):
    """Patch each thought j with the run's own thought j: logits must not change."""
    T = n_thoughts(cfg, k)
    prompt, _ = make_batch(n, k, cfg.N, gen)
    logits, th = model(prompt, T)
    maxdiff, bitwise = 0.0, True
    for j in range(1, T + 1):
        lp, _ = model(prompt, T, patch={j: th[j - 1].clone()})
        maxdiff = max(maxdiff, (lp - logits).abs().max().item())
        bitwise &= bool(torch.equal(lp, logits))
    return {"maxdiff": maxdiff, "bitwise_equal": bitwise}
