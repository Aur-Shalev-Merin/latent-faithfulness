# PREREG: When are latent thoughts load-bearing?

Preregistration for Phase 1 of `SPEC.md`. Committed before any grid run.
Part A below is section 5 of the spec, copied verbatim. Part B fixes the
operational details that section 5 leaves open. Both are frozen once this file is
committed. Any later deviation goes in `REPORT.md`, not here.

---

# Part A: spec section 5 (verbatim)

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

# Part B: operational definitions (fixed before the grid)

These resolve ambiguities in Part A without changing its hypotheses, thresholds or metrics.

## B1. Measurements

- **Training.** Every run uses the adaptive curriculum up to `K = k*` with the starter-code stopping rule. Every 250 steps, accuracy at `kmax` is measured on 500 fresh samples. A stage ends when that accuracy is ≥ 0.95, the stage reaches 5,000 steps, or training reaches 20,000 steps. Training ends after stage `k*` or at 20,000 steps. There is no extra training after the last stage. (Known consequence: a slow learner can stop with a 500-sample check just above 0.95 and then score just under 0.95 on the 4,000-sample evaluation, which makes it non-converged. This rule is not changed.)
- **`acc(L, k*, cond)`:** argmax accuracy at `k = k*` on 4,000 samples, drawn from an evaluation random stream that is independent of the training stream.
- **Chance:** `E_f[ max_v |{x : f^k(x) = v}| / N ]`, estimated over 50,000 random functions. This is the best accuracy a predictor can reach if it knows `f` but not `x`.
- **Converged run:** latent `acc ≥ 0.95` at `k*`.
- **ISR:** 2,000 valid pairs per (run, j), for every `j = 1..k*`. The patch replaces thought j both as the vector appended to the context and as the vector returned. Later thoughts are recomputed. The answer is the argmax. `ISR_first = ISR(j = 1)`, and `ISR_mean` is the mean over j.
- **Eligible cell:** a cell `(L, k*)` with at least 2 of its 3 latent seeds converged. A cell's `ISR_first` is the **mean over its converged seeds**. Min and max across seeds are reported as well.

## B2. `D*(L)` and gap

- `D*(L)` = the largest `k ∈ {1..6}` for which the mean over the 3 seeds of baseline `acc(L, k)` is ≥ 0.95, where the baseline model is trained with `k* = k` and evaluated at `k`. If no k qualifies, `D*(L) = 0`. "Largest" is taken literally even if accuracy is not monotone in k. Any non-monotonicity is reported.
- `gap = k* − D*(L)`.

## B3. Decision rules

- **P1:** *supported* if every eligible `gap ≤ 0` cell has `ISR_first < 0.3`; *partially supported* if a strict majority does; *not supported* otherwise.
- **P2:** *supported* if every eligible `gap ≥ 1` cell has `ISR_first > 0.7`; *partially supported* if a strict majority does; *not supported* otherwise.
- **F1 triggered:** a strict majority (> 50%) of eligible `gap ≤ 0` cells have `ISR_first > 0.7`.
- **F2 triggered:** a strict majority of eligible `gap ≥ 1` cells have `ISR_first < 0.3`. These cells are converged, so latent acc ≥ 0.95 holds by construction.
- A prediction or falsifier with no eligible cells in its gap range is reported as **not evaluable**. It is never counted as support.
- **H1 is falsified** if F1 or F2 is triggered.
- **P3 (sharp transition).** Both fits below use all converged runs in eligible cells, one point per run, pooled over L. Uncertainty comes from a bootstrap with 2,000 resamples, which resamples each eligible cell's converged runs with replacement, with `D*` held fixed. 95% CIs are the 2.5th to 97.5th percentiles.
  - **Spec fit (reported as required):** a 2-parameter logistic, `ISR_first ≈ σ(a + b · gap)`. It is fitted by fractional binomial cross-entropy with b in [−20, 20]. We report the slope b and its bootstrap CI.
  - **Sharpness fit (used for the decision):** a 4-parameter logistic, `ISR_first ≈ lo + (hi − lo) · σ(b4 · (gap − m))`, with `0 ≤ lo ≤ hi ≤ 1`, `b4 ∈ [0.05, 20]` and `m ∈ [−6, 7]`. It is fitted by least squares: `(b4, m)` comes from a grid (60 log-spaced b4 values, m in steps of 0.05), and lo and hi are solved in closed form. *Why:* the 2-parameter curve is pinned to asymptotes 0 and 1. In a synthetic check run before this file was committed, a perfect step from a plateau of 0.1 to a plateau of 0.9 at gap 0.5 got a 2-parameter slope of only 0.98, so that slope cannot tell "sharp" from "smooth". The 4-parameter b4 can.
  - **P3 supported (sharp):** all four of these hold:
    - the 2-parameter b > 0 and its CI lower bound is > 0 (ISR rises with gap);
    - `hi − lo ≥ 0.4`;
    - the CI lower bound of b4 is ≥ `2 ln(7/3) ≈ 1.695`, so the 30%→70% part of the rise spans at most 1 gap unit;
    - the 95% CI of m lies inside [−0.5, 1.5], so the transition sits at the depth boundary.
  - **Not supported:** the 2-parameter b ≤ 0, or its CI includes 0 (no rise).
  - **Ambiguous / graded:** every other case. ISR rises, but not sharply or not at the boundary. This is reported as partial support for a graded H1 only.
  - **Not evaluable:** either side of the boundary (`gap ≤ 0` or `gap ≥ 1`) has no eligible runs.

## B4. Implementation details

- Token layout is fixed for all cells (6 hop tokens, vocab 19, max length 21), so the architecture is identical across the grid. For N = 10 this matches the starter's layout at K = 4.
- The model is initialized right after `torch.manual_seed(seed)`, so baseline and latent runs with the same (L, seed) start from identical weights.
- Thoughts are computed with a per-layer key/value cache instead of the starter's full recompute. Under the causal mask the two compute the same thing, because earlier positions never attend to later ones. `tests/test_sanity.py` checks that logits, thoughts, patched logits and parameter gradients match full recompute within 1e-5. The cache makes latent training 3.6–4.5× cheaper on CPU. The model's parameters and initialization are still those of the starter's `nn.TransformerEncoder`.
- The attention read-out re-runs the final sequence through the `nn.TransformerEncoderLayer` modules with attention weights returned. Its logits are checked against the cached forward on every run. The PyTorch multi-head-attention fast path is disabled.
- Training and evaluation use separate `torch.Generator` streams derived from the run seed: training data, curriculum checks, evaluation, ISR pairs, ablations, probe and attention. Evaluation samples are not filtered against training batches. The chance that an evaluation sample exactly matches any training sample is about 1e-5 per sample.
- CPU only, 1 thread per run, runs in parallel across cores. The torch version is recorded in every run's JSON.
- Secondary metrics (spec 4.4):
  - **Mean ablation:** replaces thought j with its mean over a separate batch of 4,000 samples. **Zero ablation:** replaces it with zeros. The drop is clean acc minus ablated acc, on 4,000 samples.
  - **Probe:** as in the starter (8,000 train / 2,000 test samples, 300 full-batch Adam steps, lr 1e-2).
  - **Attention to x:** the attention weight onto the x position in the final pass (prompt + thoughts + EOT), averaged over heads and 2,000 samples. It is reported per layer and per query position (BOT, t1..tT, EOT). The output at BOT is thought 1, the output at t_j is thought j+1, and the output at EOT is the answer.
- **Recorded but not used in any decision rule (exploratory):**
  - ISR restricted to pairs where the model answers both A and B correctly without patching.
  - Accuracy at every k ≤ k*.
  - Attention to x, max over heads.
  - A runtime identity-patch check on every trained latent model.

## B5. Disclosure: what had been seen before this commit

- **Synthetic run files** (made-up ISR values) were used to debug `src/analyze.py`. That check exposed the 2-parameter-logistic problem described under P3, and the 4-parameter sharpness rule was adopted as a result. This happened before any real ISR had been computed.
- **One pipeline/timing trial:** latent, L=3, k*=3, seed 7, which is a seed outside the grid. Its results were seen: acc 1.00, ISR by thought j = (0.000, 0.0005, 0.9995), so the first two thoughts were bypassed and the last one was load-bearing. No rule, threshold or metric was changed after seeing it. The run is not part of the grid and is not used in any analysis.
- **The sanity/reproduction tests in `tests/test_sanity.py`.** These report L=2, k*=4, seed 0 accuracies for both conditions. They report no faithfulness metrics.
- **Fixed before seeing any of the above:** the hypotheses, thresholds and metrics of Part A, and B1–B4 apart from the P3 sharpness fit.
