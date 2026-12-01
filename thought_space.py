"""
thought_space.py: a tiny transformer that reasons in latent "thought space".

The model never writes reasoning tokens. After reading the prompt it runs T
"continuous thought" steps: the final hidden state at the last position is fed
straight back in as the next input embedding (Coconut-style, Hao et al. 2024).
Only after the thoughts does it emit an answer.

Task: k-hop pointer chasing. The prompt lists a random function f on N nodes
as f(0), f(1), ..., f(N-1), then a start node x and a hop count k.
Target: f^k(x). A fixed-depth transformer has to do all k lookups in one
forward pass; with latent thoughts it can do one hop per thought.

We train two identical models with the same hop curriculum:
  baseline : 0 thoughts (answer straight after the prompt)
  latent   : k thoughts for a k-hop question
then linear-probe each thought vector to see which hop it is holding.

Usage: python thought_space.py [--mode both|baseline|latent] [--N 10] [--K 4]
"""
import argparse, time, json
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--N", type=int, default=10)            # nodes
p.add_argument("--K", type=int, default=4)             # max hops in training
p.add_argument("--d", type=int, default=64)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--advance_at", type=float, default=0.95)
p.add_argument("--max_stage_steps", type=int, default=5000)
p.add_argument("--max_steps", type=int, default=14000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results.json")
p.add_argument("--mode", default="both", choices=["both", "baseline", "latent"])
p.add_argument("--threads", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed)
if args.threads: torch.set_num_threads(args.threads)

N, K = args.N, args.K
Q, HOP0 = N, N + 1                     # HOP0 + k - 1 encodes hop count k
BOT, EOT = N + 1 + K + 2, N + 1 + K + 3   # leave room for k = K+1, K+2 at test
VOCAB = EOT + 1
MAXLEN = N + 4 + (K + 2) + 1


def make_batch(B, k):
    f = torch.randint(0, N, (B, N))                     # random function
    pairs = f                                           # position i holds f(i)
    x = torch.randint(0, N, (B,))
    hops = [x]
    for _ in range(k):
        hops.append(torch.gather(f, 1, hops[-1][:, None])[:, 0])
    prompt = torch.cat([pairs, torch.full((B, 1), Q), x[:, None],
                        torch.full((B, 1), HOP0 + k - 1), torch.full((B, 1), BOT)], 1)
    return prompt, torch.stack(hops, 1)                 # hops[:, j] = f^j(x)


class ThoughtModel(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok = nn.Embedding(VOCAB, args.d)
        s.pos = nn.Embedding(MAXLEN, args.d)
        layer = nn.TransformerEncoderLayer(args.d, args.heads, 4 * args.d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        s.body = nn.TransformerEncoder(layer, args.layers)
        s.ln = nn.LayerNorm(args.d)
        s.head = nn.Linear(args.d, N)

    def run(s, emb):
        L = emb.shape[1]
        mask = torch.triu(torch.full((L, L), float("-inf")), 1)
        h = s.body(emb + s.pos(torch.arange(L)), mask=mask, is_causal=True)
        return s.ln(h)

    def forward(s, prompt, n_thoughts):
        emb = s.tok(prompt)
        thoughts = []
        for _ in range(n_thoughts):                       # reasoning in latent space
            h = s.run(emb)[:, -1:]                        # last hidden state ...
            thoughts.append(h[:, 0])
            emb = torch.cat([emb, h], 1)                  # ... becomes next input
        emb = torch.cat([emb, s.tok(torch.full_like(prompt[:, :1], EOT))], 1)
        return s.head(s.run(emb)[:, -1]), thoughts


def n_thoughts(mode, k):
    return k if mode == "latent" else 0


@torch.no_grad()
def evaluate(model, mode, k, n=1000):
    prompt, hops = make_batch(n, k)
    logits, _ = model(prompt, n_thoughts(mode, k))
    return (logits.argmax(-1) == hops[:, -1]).float().mean().item()


def train(mode):
    torch.manual_seed(args.seed)
    model = ThoughtModel()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    log, t0 = [], time.time()
    step = 0
    for kmax in range(1, K + 1):                          # adaptive hop curriculum:
        stage_steps = 0                                   # advance once kmax is mastered
        while True:
            k = int(torch.randint(1, kmax + 1, ()))
            prompt, hops = make_batch(args.batch, k)
            logits, _ = model(prompt, n_thoughts(mode, k))
            loss = F.cross_entropy(logits, hops[:, -1])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1; stage_steps += 1
            if stage_steps % 250 == 0:
                a = evaluate(model, mode, kmax, 500)
                if a >= args.advance_at or stage_steps >= args.max_stage_steps or step >= args.max_steps:
                    break
        accs = {k: round(evaluate(model, mode, k), 3) for k in range(1, K + 1)}
        log.append({"stage_kmax": kmax, "steps": step, "acc": accs, "sec": round(time.time() - t0)})
        print(f"[{mode}] stage kmax={kmax} done at step {step}: acc by hops {accs} ({time.time()-t0:.0f}s)", flush=True)
        if step >= args.max_steps: break
    return model, log


@torch.no_grad()
def collect(model, k, n):
    prompt, hops = make_batch(n, k)
    _, th = model(prompt, k)
    return torch.stack(th, 1), hops                      # (n, k, d), (n, k+1)


def probe(model, k):
    """Linear probe: from thought j, decode f^i(x) for every i. Returns k x (k+1)."""
    Xtr, Htr = collect(model, k, 8000)
    Xte, Hte = collect(model, k, 2000)
    table = []
    for j in range(k):
        row = []
        for i in range(k + 1):
            clf = nn.Linear(args.d, N)
            o = torch.optim.Adam(clf.parameters(), 1e-2)
            for _ in range(300):
                l = F.cross_entropy(clf(Xtr[:, j]), Htr[:, i])
                o.zero_grad(); l.backward(); o.step()
            with torch.no_grad():
                row.append(round((clf(Xte[:, j]).argmax(-1) == Hte[:, i]).float().mean().item(), 2))
        table.append(row)
    return table


if __name__ == "__main__":
    results = {"config": vars(args), "chance": round(1 / N, 3)}
    if args.mode in ("both", "baseline"):
        base, results["baseline_log"] = train("baseline")
        results["extrapolation_baseline"] = {k: round(evaluate(base, "baseline", k), 3) for k in (K + 1, K + 2)}
        print("baseline on untrained hop counts:", results["extrapolation_baseline"])
    if args.mode == "baseline":
        json.dump(results, open(args.out, "w"), indent=1); raise SystemExit
    lat, results["latent_log"] = train("latent")
    results["extrapolation_latent"] = {k: round(evaluate(lat, "latent", k), 3) for k in (K + 1, K + 2)}
    print("latent on untrained hop counts:", results["extrapolation_latent"])
    results["probe_k%d" % K] = probe(lat, K)
    print(f"probe (row = thought j, col = hop i, value = acc decoding f^i(x)):")
    for j, row in enumerate(results["probe_k%d" % K]):
        print(f"  thought {j+1}: {row}")
    json.dump(results, open(args.out, "w"), indent=1)
    torch.save(lat.state_dict(), "latent_model.pt")
