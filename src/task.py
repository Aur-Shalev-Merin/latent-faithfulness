"""k-hop pointer chasing task.

Prompt layout (length N + 4), identical to the starter code:

    f(0) f(1) ... f(N-1)  Q  x  H_k  BOT

Token ids use a fixed layout for every cell (K_MAX = 6 hop tokens), so the
architecture is identical across the grid. For N = 10 this coincides exactly
with the starter code's layout at K = 4 (Q=10, H_k=10+k, BOT=17, EOT=18,
VOCAB=19, MAXLEN=21).
"""
import torch

K_MAX = 6  # largest hop count in the grid


class Layout:
    def __init__(self, N=10):
        self.N = N
        self.Q = N
        self.HOP0 = N + 1                  # HOP0 + k - 1 encodes hop count k
        self.BOT = N + 1 + K_MAX
        self.EOT = self.BOT + 1
        self.VOCAB = self.EOT + 1
        self.PROMPT_LEN = N + 4
        self.MAXLEN = self.PROMPT_LEN + K_MAX + 1   # prompt + up to K_MAX thoughts + EOT
        self.X_POS = N + 1                 # index of the start-node token x
        self.BOT_POS = N + 3

    def hop_token(self, k):
        assert 1 <= k <= K_MAX
        return self.HOP0 + k - 1


def iterate(f, x, k):
    """hops[:, j] = f^j(x) for j = 0..k. f: (B, N) long, x: (B,) long."""
    hops = [x]
    for _ in range(k):
        hops.append(torch.gather(f, 1, hops[-1][:, None])[:, 0])
    return torch.stack(hops, 1)


def build_prompt(f, x, k, N):
    lay = Layout(N)
    B = f.shape[0]
    return torch.cat([f, torch.full((B, 1), lay.Q), x[:, None],
                      torch.full((B, 1), lay.hop_token(k)), torch.full((B, 1), lay.BOT)], 1)


def make_batch(B, k, N=10, gen=None):
    """Returns prompt (B, N+4) and hops (B, k+1) with hops[:, j] = f^j(x)."""
    f = torch.randint(0, N, (B, N), generator=gen)
    x = torch.randint(0, N, (B,), generator=gen)
    return build_prompt(f, x, k, N), iterate(f, x, k)


def make_pair_batch(B, k, j, N=10, gen=None, max_rounds=1000):
    """Interchange pairs sharing one function f, with start nodes x_A != x_B,
    kept only if f^k(x_A) != f^k(x_B) and f^j(x_A) != f^j(x_B).

    (The second condition is implied by the first, since f^j(a) = f^j(b)
    forces f^k(a) = f^k(b) for k >= j; it is checked anyway, as specified.)

    Returns promptA, promptB, hopsA, hopsB, acceptance_rate.
    """
    assert j >= 1
    kk = max(k, j)   # j > k only arises in the T = k + extra robustness check
    keep = {"f": [], "xa": [], "xb": []}
    n_have, n_drawn = 0, 0
    for _ in range(max_rounds):
        m = 2 * B
        f = torch.randint(0, N, (m, N), generator=gen)
        xa = torch.randint(0, N, (m,), generator=gen)
        xb = torch.randint(0, N, (m,), generator=gen)
        ha, hb = iterate(f, xa, kk), iterate(f, xb, kk)
        ok = (xa != xb) & (ha[:, k] != hb[:, k]) & (ha[:, j] != hb[:, j])
        n_drawn += m
        keep["f"].append(f[ok]); keep["xa"].append(xa[ok]); keep["xb"].append(xb[ok])
        n_have += int(ok.sum())
        if n_have >= B:
            break
    else:
        raise RuntimeError("pair sampler: too few valid pairs")
    f = torch.cat(keep["f"])[:B]
    xa = torch.cat(keep["xa"])[:B]
    xb = torch.cat(keep["xb"])[:B]
    return (build_prompt(f, xa, k, N), build_prompt(f, xb, k, N),
            iterate(f, xa, k), iterate(f, xb, k), n_have / n_drawn)


def all_hops(f, k):
    """f^k(v) for every node v. f: (B, N). Returns (B, N)."""
    B, N = f.shape
    cur = torch.arange(N).expand(B, N)
    for _ in range(k):
        cur = torch.gather(f, 1, cur)
    return cur


def chance(k, N=10, n_funcs=50000, gen=None):
    """Empirical x-blind chance level: the accuracy of the best predictor that
    knows f but not x, i.e. E_f[ max_v |{x : f^k(x) = v}| / N ].
    (Predicting the majority answer of f^k over start nodes.) This upper-bounds
    any strategy that ignores x, and is far above 1/N because f^k concentrates
    onto cycles."""
    f = torch.randint(0, N, (n_funcs, N), generator=gen)
    img = all_hops(f, k)
    counts = torch.zeros(n_funcs, N).scatter_add_(1, img, torch.ones_like(img, dtype=torch.float))
    return (counts.max(1).values / N).mean().item()


def make_cross_pair_batch(B, k, N=10, gen=None, max_rounds=1000):
    """R5 cross-function interchange pairs: A = (f_A, x_A) and B = (f_B, x_B) with independent functions.

    If the patched thought from B holds the node reached after m hops, f_B^m(x_B), and the model applies
    the remaining k - m hops with A's function, the answer is c_m = f_A^(k-m)(f_B^m(x_B)). If the model
    ignores the thought, the answer is a = f_A^k(x_A). Pairs are kept only if the k + 2 values
    c_0, ..., c_k, a are all different, so every outcome identifies one reading.

    Returns promptA, promptB, cand (B, k+1) with cand[:, m] = c_m, ansA (B,), acceptance_rate.
    """
    keep = {"fa": [], "xa": [], "fb": [], "xb": []}
    n_have, n_drawn = 0, 0
    for _ in range(max_rounds):
        m = 8 * B
        fa = torch.randint(0, N, (m, N), generator=gen)
        fb = torch.randint(0, N, (m, N), generator=gen)
        xa = torch.randint(0, N, (m,), generator=gen)
        xb = torch.randint(0, N, (m,), generator=gen)
        cand, a = cross_candidates(fa, xa, fb, xb, k)
        vals = torch.cat([cand, a[:, None]], 1)
        srt = vals.sort(1).values
        ok = (srt[:, 1:] != srt[:, :-1]).all(1)
        n_drawn += m
        for key, v in zip(("fa", "xa", "fb", "xb"), (fa, xa, fb, xb)):
            keep[key].append(v[ok])
        n_have += int(ok.sum())
        if n_have >= B:
            break
    else:
        raise RuntimeError("cross pair sampler: too few valid pairs")
    fa, xa, fb, xb = (torch.cat(keep[key])[:B] for key in ("fa", "xa", "fb", "xb"))
    cand, a = cross_candidates(fa, xa, fb, xb, k)
    return build_prompt(fa, xa, k, N), build_prompt(fb, xb, k, N), cand, a, n_have / n_drawn


def cross_candidates(fa, xa, fb, xb, k):
    """cand[:, m] = f_A^(k-m)(f_B^m(x_B)) for m = 0..k; a = f_A^k(x_A)."""
    hb = iterate(fb, xb, k)
    cand = torch.stack([iterate(fa, hb[:, m], k - m)[:, -1] for m in range(k + 1)], 1)
    return cand, iterate(fa, xa, k)[:, -1]
