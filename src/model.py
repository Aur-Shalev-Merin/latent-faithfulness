"""Thought-space transformer (refactored from the starter's ThoughtModel).

Pre-LN decoder-only transformer: nn.TransformerEncoder with a causal mask,
learned positional embeddings and a final LayerNorm. Continuous thoughts: run the model, take the final-LN hidden state at the last
position, append it as the next input embedding (plus its positional embedding).
The starter did this by full recompute; `forward` uses a per-layer key/value
cache instead, which is the same computation under the causal mask (earlier
positions never see later ones) and is checked against full recompute in tests.
After T thoughts an EOT token is appended and the answer is read there.

R6 only: with `block_start = True` (default False, which leaves every earlier round bit-for-bit
unchanged), positions after the prompt (thoughts and EOT) cannot attend to the start node x or to the
prompt tokens after it (H_k, BOT), which are the only prompt positions that can carry x. The function
listing and the query token stay visible. The start node can then reach the answer only through the
fed-back thought vectors. The flag is an attribute, not a parameter, so it is not saved with the weights.

R10 only: `forward_coconut` and `generate_coconut` run the Coconut format of curriculum stage s: the prompt,
s thoughts, EOT, then the written steps not yet replaced by thoughts (node tokens f^{s+1}(x), ..., f^k(x)),
and the answer after them. With s = k there are no written steps and both equal `forward` (tested).
Neither touches `forward`, so every earlier round is unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from task import Layout

# Use the same (non-fused) code path in training and evaluation, so that the
# instrumented forward used for attention read-out matches exactly.
if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
    torch.backends.mha.set_fastpath_enabled(False)


class ThoughtModel(nn.Module):
    def __init__(self, N=10, d=64, layers=2, heads=4, ff_mult=4, dropout=0.0):
        super().__init__()
        self.lay = Layout(N)
        self.N, self.d = N, d
        self.tok = nn.Embedding(self.lay.VOCAB, d)
        self.pos = nn.Embedding(self.lay.MAXLEN, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff_mult * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, N)
        self._masks = {}
        self.block_start = False                       # R6: see module docstring

    def _blocked(self):
        """R6: prompt positions hidden from every later position when block_start is on (x, H_k, BOT)."""
        return slice(self.N + 1, self.lay.BOT_POS + 1)

    def _mask(self, L, device):
        key = (L, str(device), self.block_start)
        if key not in self._masks:
            m = torch.triu(torch.full((L, L), float("-inf"), device=device), 1)
            if self.block_start:
                m[self.lay.PROMPT_LEN:, self._blocked()] = float("-inf")
            self._masks[key] = m
        return self._masks[key]

    def run(self, emb):
        L = emb.shape[1]
        h = self.body(emb + self.pos(torch.arange(L, device=emb.device)),
                      mask=self._mask(L, emb.device), is_causal=not self.block_start)
        return self.ln(h)

    # ---- one pre-LN layer on new positions, attending to cached keys/values.
    # Uses the nn.TransformerEncoderLayer's own parameters; same math as its forward.
    def _layer_step(self, layer, x, cache):
        B, s, d = x.shape
        H = layer.self_attn.num_heads
        xn = layer.norm1(x)
        qkv = F.linear(xn, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = (t.view(B, s, H, d // H).transpose(1, 2) for t in qkv.split(d, -1))
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        if s == 1 and self.block_start:     # R6: a position after the prompt, x/H_k/BOT hidden
            m = torch.zeros(1, k.shape[2], dtype=q.dtype, device=q.device)
            m[:, self._blocked()] = float("-inf")
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        elif s == 1:    # single new position: attends to every cached position and itself
            a = F.scaled_dot_product_attention(q, k, v)
        elif cache is None:     # prompt block (no cache): causal
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:           # R10: several new positions after a cache; all cached positions visible, causal within
            assert not self.block_start
            Lc = k.shape[2] - s
            m = torch.zeros(s, k.shape[2], dtype=q.dtype, device=q.device)
            m[:, Lc:] = torch.triu(torch.full((s, s), float("-inf"), dtype=q.dtype, device=q.device), 1)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        a = layer.self_attn.out_proj(a.transpose(1, 2).reshape(B, s, d))
        x = x + layer.dropout1(a)
        x = x + layer._ff_block(layer.norm2(x))
        return x, (k, v)

    def _step(self, x, caches):
        new = []
        for layer, c in zip(self.body.layers, caches):
            x, c = self._layer_step(layer, x, c)
            new.append(c)
        return self.ln(x), new

    def forward(self, prompt, T, patch=None, recompute=False):
        """prompt: (B, P) tokens. T: number of thoughts.
        patch: optional {j: (B, d) tensor}, j in 1..T. At thought step j the
        replacement is used instead of the computed hidden state, both for the
        vector that is appended and the one that is returned.
        recompute=True runs the starter's full-recompute loop (no KV cache);
        the default cached loop is mathematically identical under the causal
        mask (tested in tests/test_sanity.py) and much cheaper.
        Returns (logits (B, N), thoughts: list of T tensors (B, d))."""
        patch = patch or {}
        for j in patch:
            if not 1 <= j <= T:
                raise ValueError(f"patch index {j} outside 1..{T}")
        if recompute:
            return self._forward_recompute(prompt, T, patch)
        P = prompt.shape[1]
        dev = prompt.device
        h, caches = self._step(self.tok(prompt) + self.pos(torch.arange(P, device=dev)),
                               [None] * len(self.body.layers))
        h = h[:, -1]
        thoughts = []
        for j in range(1, T + 1):
            if j in patch:
                h = patch[j].to(h.dtype)
            thoughts.append(h)
            x = (h + self.pos.weight[P + j - 1])[:, None]
            h, caches = self._step(x, caches)
            h = h[:, -1]
        x = self.tok(torch.full_like(prompt[:, :1], self.lay.EOT)) + self.pos.weight[P + T]
        h, _ = self._step(x, caches)
        return self.head(h[:, -1]), thoughts

    # ---- R10: Coconut curriculum format (see module docstring)
    def _prompt_thoughts(self, prompt, T, patch):
        """Prompt and T thoughts with the KV cache, exactly as in `forward`. Returns (thoughts, caches, P)."""
        P = prompt.shape[1]
        dev = prompt.device
        h, caches = self._step(self.tok(prompt) + self.pos(torch.arange(P, device=dev)),
                               [None] * len(self.body.layers))
        h = h[:, -1]
        thoughts = []
        for j in range(1, T + 1):
            if j in patch:
                h = patch[j].to(h.dtype)
            thoughts.append(h)
            x = (h + self.pos.weight[P + j - 1])[:, None]
            h, caches = self._step(x, caches)
            h = h[:, -1]
        return thoughts, caches, P

    def forward_coconut(self, prompt, T, written, patch=None):
        """Teacher-forced stage-T sequence: prompt, T thoughts, EOT, written (B, W) node tokens.
        Returns (logits (B, W + 1, N), thoughts): the output at EOT and at each written token, i.e. the
        predictions of written[:, 0], ..., written[:, W-1] and of the answer."""
        patch = patch or {}
        thoughts, caches, P = self._prompt_thoughts(prompt, T, patch)
        toks = torch.cat([torch.full_like(prompt[:, :1], self.lay.EOT), written], 1)
        W1 = toks.shape[1]
        x = self.tok(toks) + self.pos(torch.arange(P + T, P + T + W1, device=prompt.device))
        h, _ = self._step(x, caches)
        return self.head(h), thoughts

    @torch.no_grad()
    def generate_coconut(self, prompt, T, k, patch=None):
        """Greedy stage-T run: prompt, T thoughts, EOT, then the model writes the k - T remaining steps one
        node token at a time, and the answer is read after the last one (at EOT when T = k).
        Returns (answer logits (B, N), written tokens (B, k - T), thoughts)."""
        patch = patch or {}
        thoughts, caches, P = self._prompt_thoughts(prompt, T, patch)
        x = self.tok(torch.full_like(prompt[:, :1], self.lay.EOT)) + self.pos.weight[P + T]
        h, caches = self._step(x, caches)
        logits = self.head(h[:, -1])
        written = []
        for i in range(1, k - T + 1):
            w = logits.argmax(-1)
            written.append(w)
            x = (self.tok(w) + self.pos.weight[P + T + i])[:, None]
            h, caches = self._step(x, caches)
            logits = self.head(h[:, -1])
        W = torch.stack(written, 1) if written else prompt[:, :0]
        return logits, W, thoughts

    def _forward_recompute(self, prompt, T, patch):
        emb = self.tok(prompt)
        thoughts = []
        for j in range(1, T + 1):
            h = self.run(emb)[:, -1]
            if j in patch:
                h = patch[j].to(h.dtype)
            thoughts.append(h)
            emb = torch.cat([emb, h[:, None]], 1)
        emb = torch.cat([emb, self.tok(torch.full_like(prompt[:, :1], self.lay.EOT))], 1)
        return self.head(self.run(emb)[:, -1]), thoughts

    @torch.no_grad()
    def forward_with_attn(self, prompt, T, patch=None):
        """Same as forward, plus per-layer attention weights of the final pass
        (prompt + T thoughts + EOT). Because attention is causal, rows for
        positions BOT..t_{T-1} equal those of the passes that produced each
        thought. Returns logits, thoughts, attn: list over layers of (B, H, S, S),
        and the final hidden states (B, S, d)."""
        logits, thoughts = self.forward(prompt, T, patch)
        emb = self.tok(prompt)
        if thoughts:
            emb = torch.cat([emb, torch.stack(thoughts, 1)], 1)
        emb = torch.cat([emb, self.tok(torch.full_like(prompt[:, :1], self.lay.EOT))], 1)
        S = emb.shape[1]
        mask = self._mask(S, emb.device)
        x = emb + self.pos(torch.arange(S, device=emb.device))
        attn = []
        for layer in self.body.layers:            # replicate pre-LN layer forward
            xn = layer.norm1(x)
            a, w = layer.self_attn(xn, xn, xn, attn_mask=mask, need_weights=True,
                                   average_attn_weights=False)
            x = x + layer.dropout1(a)
            x = x + layer._ff_block(layer.norm2(x))
            attn.append(w)
        h = self.ln(x)
        logits2 = self.head(h[:, -1])
        return logits, thoughts, attn, h, logits2
