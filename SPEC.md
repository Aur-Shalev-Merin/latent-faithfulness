# Spec: When are latent thoughts load-bearing?

Task brief for a Claude Code agent. Read the whole document before writing code. The starter implementation is `thought_space.py` (provided alongside this file).

---

## 1. Goal in one paragraph

We train small transformers that reason in "thought space" (Coconut-style continuous thought: the final hidden state at the last position is fed back in as the next input embedding, with no tokens emitted in between). In a toy pointer-chasing task, these thoughts appeared to act as a faithful register that holds one hop per thought. Papers on fine-tuned LLMs instead find latent thoughts acting as placeholders that the model does not actually use. We will test one hypothesis that would reconcile the two:

> **H1: Latent thoughts become load-bearing only when the task needs more sequential steps than the network's depth can do in a single forward pass. When depth alone suffices, the thoughts degrade into placeholders.**

The deliverable is a clean experiment that can **falsify** H1, plus an honest report of which outcome happened.

---

## 2. Background (short; for context only)

- **Coconut** (Hao et al., 2024, arXiv 2412.06769): chain of continuous thought. Latent thoughts replace CoT tokens.
- **Reasoning by Superposition** (Zhu, Hao et al., 2025, arXiv 2505.12514): a 2-layer transformer with D continuous thoughts can solve graph reachability; the thoughts hold multiple frontiers in superposition.
- **Emergence of Superposition** (ICLR 2026, arXiv 2509.23365): the training dynamics of that mechanism.
- **Do Latent Tokens Think?** (arXiv 2512.21711): in fine-tuned LLMs, Coconut tokens are largely insensitive to perturbation and act as placeholders, and the models lean on shortcuts.
- **The Illusion of Superposition?** (arXiv 2604.06374): when superposition arises in latent CoT and when it collapses.
- **Do Latent-CoT Models Think Step-by-Step?** (arXiv 2602.00449): probes plus activation patching on CODI-style latent CoT.

Key methodological point taken from this literature: **a linear probe that decodes the right value only shows the information is present, not that the model uses it.** The primary metric must be causal (interchange intervention), not a probe.

---

## 3. Starter code: what exists and what we learned

`thought_space.py` implements:

- **Task:** k-hop pointer chasing. A random function `f: [N] -> [N]` is listed in index order (`f(0), f(1), ..., f(N-1)`), followed by a query token `Q`, a start node `x`, a hop-count token `H_k`, and `BOT`. The target is `f^k(x)`.
- **Model:** a pre-LN decoder-only transformer (`nn.TransformerEncoder` with a causal mask), learned positional embeddings and a final LayerNorm. Thoughts are produced by full recompute (no KV cache): run the model, take the final-LN hidden state at the last position, append it as the next input embedding, and add positional embeddings as usual. After `T` thoughts an `EOT` token is appended and the answer is read from its output.
- **Conditions:** `baseline` (T = 0) and `latent` (T = k).
- **Adaptive hop curriculum:** stage `kmax = 1..K` samples `k ~ Uniform{1..kmax}` and advances once accuracy at `kmax` reaches 0.95 (checked every 250 steps) or a step cap is hit.
- **A linear probe** on each thought vector.

Results so far (N = 10, d = 64, 2 layers, 4 heads, batch 128, AdamW lr 1e-3):

| | k=2 | k=3 | k=4 | steps |
|---|---|---|---|---|
| baseline | 99.8% | 86% | 75% | 11,750 |
| latent | 100% | 100% | 100% | 1,250 |

The probe found thought j decodes `f^j(x)` at about 100%. This is suggestive only, since it's a probe.

**Pitfalls already hit. Do not repeat them:**
1. **Shuffled (node, f(node)) pair listings** cause a long induction-head plateau: neither model learned even 1 hop within 5k steps. Keep the index-ordered listing for the main experiment.
2. **Fixed-length curriculum stages** advance before mastery and stall the latent model. Keep the adaptive curriculum.
3. **Chance is not 1/N.** Repeated application of a random function concentrates onto cycles, so trivial accuracy is about 0.25 to 0.35 and depends on k. Always compute an empirical chance baseline: the accuracy of predicting the most likely `f^k(x)` value given only the frequency structure. The simplest version is the accuracy of the majority answer over many samples per k.
4. **Length extrapolation fails** (k = 5, 6 evaluated on a model trained to k = 4), because those positional embeddings were never trained. Never evaluate on hop counts outside the training range.

---

## 4. Experimental design

### 4.1 Grid

| Factor | Values |
|---|---|
| Layers `L` | 1, 2, 3, 4, 6 |
| Target hops `k*` | 1, 2, 3, 4, 5, 6 |
| Condition | baseline (T=0), latent (T=k) |
| Seeds | 0, 1, 2 |

Fixed across runs: `N = 10`, `d = 64`, `heads = 4`, FFN 4d, dropout 0, AdamW (lr 1e-3, wd 0.01), grad clip 1.0, batch 128, adaptive curriculum up to `K = k*`, `advance_at = 0.95`, `max_stage_steps = 5000`, `max_steps = 20000`.

**Each cell is a separate model trained with curriculum up to `k*`.** Measurements are taken at `k = k*`. Do not train one model to K = 6 and evaluate it at smaller k: mechanisms shared across hop counts would confound the test.

Total: 5 × 6 × 2 × 3 = 180 runs. These are tiny models; use a GPU if one is available, otherwise run in parallel across CPU cores.

### 4.2 Definitions

- **`acc(L, k, cond)`:** final-answer accuracy at k on 4,000 fresh samples.
- **Depth capacity `D*(L)`:** the largest k with `baseline acc ≥ 0.95` (mean over seeds). This is the "depth alone suffices" boundary.
- **Converged run:** latent `acc ≥ 0.95` at `k*`. Faithfulness metrics are only meaningful on converged latent runs. Report non-converged runs; do not drop them silently.

### 4.3 Primary metric: Interchange Success Rate (ISR)

For a latent model at hop count k and thought index j (1 ≤ j ≤ k):

1. Sample a function f and two start nodes `x_A ≠ x_B`. Keep the pair only if `f^k(x_A) ≠ f^k(x_B)` **and** `f^j(x_A) ≠ f^j(x_B)`.
2. Run B fully and record its thought vector `t_j^B`.
3. Run A, but at thought step j **replace** A's thought with `t_j^B`. Let thoughts j+1..k be computed normally from the patched context. The prompt still contains `x_A`.
4. Read the final answer.

Outcomes:
- answer = `f^k(x_B)`: the thought is **load-bearing** (the rest of the computation follows the patched pointer).
- answer = `f^k(x_A)`: the thought is **bypassed** (the model recovered the answer from the prompt through attention).
- anything else: **other**.

`ISR(L, k, j)` = the fraction of pairs giving `f^k(x_B)`. Use ≥ 2,000 valid pairs per (run, j). Report ISR for every j, plus `ISR_first` (j = 1) and `ISR_mean`.

The headline number per cell is `ISR_first`. Patching the first thought is the strongest test, because every later step has to route through it.

### 4.4 Secondary metrics

- **Necessity ablation:** replace thought j with (a) the mean thought vector at position j over a batch, and (b) zeros. Report the accuracy drop.
- **Linear probe** (as in the starter code): decode `f^i(x)` from thought j for all i. Keep this as supporting evidence only.
- **Attention to `x`:** the mean attention mass from the EOT position and from each thought position onto the token `x`, per layer. High attention to `x` together with low ISR is the signature of a bypass.

### 4.5 Sanity tests (must pass before the full grid)

- **Identity patch:** patching A with A's own thought j gives exactly A's original output (bitwise or within 1e-6 in logits).
- **Pair filter:** sampled pairs satisfy both inequality constraints.
- **Determinism:** the same seed gives the same final accuracy, up to ±0.5%, across two runs.
- **Reproduction:** `L=2, k*=4` reproduces latent ≈ 100% and baseline < 95% before the grid is launched.

---

## 5. Preregistered predictions and falsifiers

**Write `PREREG.md` containing this section verbatim and commit it before running the grid.** Do not edit it after seeing results; deviations go in the report.

Let `gap = k - D*(L)`.

**H1 predicts:**
- P1: `ISR_first < 0.3` in converged cells with `gap ≤ 0` (depth suffices, so the thoughts are placeholders).
- P2: `ISR_first > 0.7` in converged cells with `gap ≥ 1` (depth fails, so the thoughts are load-bearing).
- P3: plotted against `gap`, ISR shows a sharp transition near `gap = 0`.

**H1 is falsified if any of these holds:**
- **F1 (thoughts load-bearing even when depth suffices):** `ISR_first > 0.7` in the majority of converged `gap ≤ 0` cells. That would mean faithfulness comes from the training setup or from a learning-ease bias, not from necessity.
- **F2 (bypass despite necessity):** `ISR_first < 0.3` in the majority of converged `gap ≥ 1` cells while latent accuracy stays ≥ 0.95. That would mean information reaches the answer through a path other than the thought chain, and "thought space" is the wrong way to describe the mechanism.

**Ambiguous outcome:** ISR rises smoothly with gap and has no sharp transition. Report it as partial support for a graded version of H1, not as confirmation.

**Statistics:** 3 seeds per cell. Report the mean and min/max across seeds. Fit a logistic curve of `ISR_first` against `gap` (pooled over L) and report the slope with a bootstrap 95% CI over seeds. Cells with fewer than 2 converged seeds are reported but excluded from the falsification tests.

---

## 6. Implementation plan

### 6.1 Repo layout

```
latent-faithfulness/
  PREREG.md              # committed before any grid run
  thought_space.py       # starter; refactor into the modules below
  src/
    task.py              # make_batch(B, k, N), make_pair_batch(B, k, j, N), chance(k, N)
    model.py             # ThoughtModel with forward(prompt, T, patch=None)
    train.py             # adaptive-curriculum training loop
    metrics.py           # accuracy, ISR, ablations, probes, attention-to-x
    run_cell.py          # CLI: train + evaluate one (L, k*, cond, seed); writes JSON
    grid.py              # launches all cells, resumable, parallel
    analyze.py           # aggregates JSON -> CSV + figures
  tests/test_sanity.py   # the sanity tests from section 4.5
  results/runs/*.json    # one file per run
  results/summary.csv
  results/figures/*.png
  REPORT.md
```

### 6.2 Model change needed for patching

Extend `forward` with an optional `patch: dict[int, Tensor]` mapping a thought index j to a replacement vector of shape (B, d). At thought step j, use the replacement instead of the computed hidden state, both for the thought vector that is appended and for the one that is returned. Everything else stays unchanged.

### 6.3 Per-run output (JSON)

`config`, `converged`, `steps`, `wallclock_s`, `curriculum_log`, `acc_at_kstar`, `chance_at_kstar`, and for latent runs: `isr[j]`, `isr_outcomes[j] = {B, A, other}`, `ablation_mean[j]`, `ablation_zero[j]`, `probe[j][i]`, `attn_to_x[layer][position]`.

### 6.4 Grid runner

- Must be resumable: skip cells whose JSON already exists.
- Run baselines first, so `D*(L)` is known early.
- Log progress to stdout in one line per run.
- If a run exceeds `max_steps` without converging, save it with `converged: false`.

### 6.5 Figures

1. Heatmaps of baseline and latent accuracy (L × k), with the chance level annotated.
2. Heatmap of `ISR_first` (L × k) with the `D*(L)` boundary drawn as a step line.
3. `ISR_first` vs `gap`, one point per converged run, plus the logistic fit.
4. ISR by thought index j, for a few representative cells.
5. Attention-to-x vs ISR scatter.

---

## 7. Phase 2 (optional, only after Phase 1 is reported)

**Question:** does answer-only training produce more load-bearing thoughts than distillation from explicit CoT?

- **Explicit-CoT condition:** the model emits hop tokens `f^1(x), ..., f^k(x)` as discrete tokens, then the answer.
- **Coconut-style distillation:** start from explicit CoT, then over stages s = 1..k replace the first s hop tokens with s continuous thoughts, supervising the remaining tokens and the answer (the original Coconut recipe).
- Compare `ISR_first` against the answer-only latent model at matched (L, k), restricted to `gap ≥ 1` cells.
- **Prediction:** answer-only ISR ≥ distilled ISR. It's falsified if distilled ISR is higher by more than 0.15 in the majority of cells.

Phase 2 needs its own prereg section, committed before it is run.

---

## 8. Robustness checks (run if time allows, after Phase 1)

- **Shuffled-pair listing:** repeat a 2 × 3 subset (L ∈ {2, 4}, k ∈ {2, 4, 6}) with the shuffled (node, f(node)) format and a larger step budget (50k). This makes each hop an induction-style content lookup instead of a positional one.
- **Width:** repeat L = 2 at d = 128.
- **Thought budget mismatch:** give the latent model T = k + 2 thoughts. Do the extra thoughts become placeholders while the necessary ones stay load-bearing?

---

## 9. Ground rules

- **Do not change hypotheses, thresholds or metrics after seeing grid results.** Exploratory analyses are welcome, but label them as exploratory in the report.
- **Report every run,** including non-converged ones and seeds that disagree.
- **No per-cell hyperparameter tuning.** If a whole layer setting fails to converge, adjust globally, rerun all cells and log the change in the report.
- Seed everything (torch, Python). Record the torch version and device.
- Keep each run's evaluation on fresh samples, never on training batches.
- If a sanity test fails, stop and fix it before launching the grid.

---

## 10. REPORT.md contents

1. One-paragraph answer: P1, P2 and P3 each supported or not; F1 and F2 each triggered or not.
2. The `D*(L)` table.
3. The figures from section 6.5.
4. Non-converged runs and anomalies.
5. Deviations from PREREG.md, with reasons.
6. What the result implies for the "placeholder" findings in LLM latent-CoT papers. Keep this to a few sentences, and clearly separate it from the results.

---

## 11. Done means

- [ ] `tests/test_sanity.py` passes
- [ ] `PREREG.md` committed before the first grid run (commit hash recorded in the report)
- [ ] All 180 Phase 1 runs have JSON files
- [ ] `results/summary.csv` and all 5 figures are generated
- [ ] `REPORT.md` written, answering H1 with explicit reference to F1 and F2
