# REPORT: When are latent thoughts load-bearing? (Phase 1)

Preregistration: `PREREG.md`, committed at **`eac4ee8`** (`eac4ee8d7f11f67526ee783bbb809207d5072104`) before the first grid run. All 180 runs are in `results/runs/*.json`. Summaries are in `results/summary.csv` (one row per run), `results/cells.csv` (one row per cell), `results/analysis.json` and `results/analysis.md`. All of these are regenerated with `python src/analyze.py`.

---

## 1. Answer

**Preregistered verdict (primary metric `ISR_first`, PREREG Part B rules):**
- **H1 is not falsified.**
  - **F1 is not triggered:** 0 of 13 eligible gap ≤ 0 cells have ISR_first > 0.7.
  - **F2 is not triggered:** 0 of 11 eligible gap ≥ 1 cells have ISR_first < 0.3.
- **Its positive predictions mostly fail.**
  - **P1 is partially supported:** 8 of 13 gap ≤ 0 cells are below 0.3.
  - **P2 is not supported:** 0 of 11 gap ≥ 1 cells are above 0.7. Their cell means range from 0.33 to 0.67.
  - **P3 is ambiguous / graded.** The spec's 2-parameter logistic slope is b = 0.35, 95% CI [0.17, 0.59], so ISR_first does rise with gap. The 4-parameter fit places the step at gap m = −0.90 (CI [−1.00, 0.05]), outside the preregistered window [−0.5, 1.5]. Its slope CI lower bound is 1.29, below the 1.695 needed for "sharp", and it rises only from 0.07 to 0.49.

Under the preregistered rules, this counts as partial support for a graded H1 at most, and not as confirmation.

**What lies under those cell means (exploratory, not preregistered):**
- **ISR_first is bimodal per run, not graded.** Of the 72 converged latent runs, 61 have ISR_first < 0.1 or > 0.9.
- **The mode depends on the training trajectory (the seed).** Seed 1 bypasses thought 1 in every cell (mean 0.009). Seeds 0 and 2 mostly use it (mean 0.71 and 0.78 at gap ≥ 1).
- **Measured on any thought, H1's necessity claim holds without exception.** Every converged run at gap ≥ 1 has at least one load-bearing thought: max_j ISR_j > 0.7 in 35/35 runs.
- **Well inside the depth limit, thoughts are placeholders.** At gap ≤ −2, 0/15 runs have such a thought.
- **The switch happens one step early, at gap = 0 rather than between 0 and 1.** At gap = 0, 10 of 11 runs already have a load-bearing thought.
- **The first thought is frequently a placeholder even when later thoughts carry the chain.** The position that computes thought 2 can re-read x from the prompt.

So the spec's premise that "every later step has to route through" thought 1 does not hold in these models.

---

## 2. Depth capacity `D*(L)`

`D*(L)` is the largest k* whose baseline accuracy, averaged over 3 seeds, is ≥ 0.95. Each baseline model is trained with curriculum up to k* and evaluated at k*.

| L | D*(L) | baseline acc at k* = D* (mean [min–max]) | baseline acc at k* = D*+1 |
|---|---|---|---|
| 1 | 0 | n/a (at k* = 1: 0.268, while chance is 0.274) | 0.268 |
| 2 | 2 | 0.955 [0.950–0.958] | 0.795 |
| 3 | 3 | 0.966 [0.950–0.979] | 0.879 |
| 4 | 4 | 0.951 [0.945–0.956] | 0.801 |
| 6 | 4 | 0.981 [0.961–0.995] | 0.948 (misses by 0.002) |

- **No non-monotonicity:** every L passes the threshold for all k ≤ D*.
- **The boundaries are close calls.** For L = 2, 4 and 6, the deciding cell lies within 0.006 of 0.95. This is partly an effect of the stopping rule: training ends at the first 500-sample check ≥ 0.95 (PREREG B1).
- **Sensitivity (exploratory).** Four alternative definitions were tried: mean ≥ 0.90, mean ≥ 0.94, median ≥ 0.95, and min ≥ 0.95. They move D*(6) to 5, or shift D* for L = 2, 3, 4 down by one. **None of them changes any P1/P2/F1/F2 status.** The largest effect is under min ≥ 0.95, where F2 counts 1 of 14 cells instead of 0 of 11. Details are in `analysis.json → exploratory.Dstar_sensitivity`.
- **L = 1 cannot do even one hop in a single pass.** The baseline is at the x-blind chance level for k* = 1 and below it for larger k*. This is expected: a 1-layer model has no query that depends on x, so it cannot both fetch x and look it up.

---

## 3. Figures

### Figure 1: final accuracy at k*, baseline and latent
![fig1](results/figures/fig1_accuracy_heatmaps.png)

Chance is the accuracy of the best x-blind predictor, i.e. the majority value of f^k(·) given f. It is 0.27, 0.37, 0.44, 0.48, 0.50 and 0.50 for k = 1..6.

With L ≥ 2, 70 of 72 latent runs converge, within 250–2,750 steps. The other two miss by ≤ 0.006 (see §4). The baseline fails beyond D*(L).

### Figure 2: ISR_first heatmap with the D*(L) boundary
![fig2](results/figures/fig2_isr_first_heatmap.png)

The min–max ranges show the main problem with cell means. Almost every cell with an intermediate mean (0.3–0.7) contains one run near 0 and one near 1.

### Figure 3: ISR_first against gap, with the preregistered fits
![fig3](results/figures/fig3_isr_vs_gap.png)

| fit | parameters | 95% bootstrap CI |
|---|---|---|
| 2-parameter logistic (spec) | a = −0.79, b = 0.35 | b ∈ [0.17, 0.59] |
| 4-parameter logistic (PREREG P3) | lo = 0.07, hi = 0.49, b4 = 16.3, m = −0.90 | b4 ∈ [1.29, 20]; m ∈ [−1.00, 0.05]; rise lower bound 0.30 |

There are 70 runs in eligible cells, and the bootstrap uses 2,000 resamples, resampling runs within cells. The upper plateau near 0.5 is the average of two run populations (ISR ≈ 0 and ISR ≈ 1). It is not a graded level of faithfulness.

### Figure 4: interchange outcomes by patched thought index
![fig4](results/figures/fig4_isr_by_thought.png)

Outcomes are pooled over converged seeds. Across all converged runs and all j, the outcomes are 54.5% B (load-bearing), 43.9% A (bypassed) and 1.6% other. Patching almost always yields *either* f^k(x_B) *or* f^k(x_A). It rarely gives garbage.

### Figure 5: attention to x vs. ISR
![fig5](results/figures/fig5_attn_vs_isr.png)

- **(a) and (b), the per-run summaries:** these are weak predictors of ISR_first.
- **(c), per thought (exploratory, added after seeing results):** the attention to x from the position that *consumes* thought j (it holds t_j and computes t_{j+1}) predicts whether thought j is bypassed. Pearson r = −0.59 over 176 (run, j < k*) pairs.
  - When that attention is ≥ 0.5, mean ISR_j is 0.15, and 78% of these pairs have ISR_j < 0.1.
  - When it is < 0.1, mean ISR_j is 0.79.

These bin figures are computed over all 184 such pairs in the 72 converged runs. This is the bypass signature anticipated in spec §4.4: the next position re-reads x from the prompt and recomputes, instead of using the thought.

### Exploratory figures (not preregistered)

**Figure 6:** ISR at thought 1 (left) vs. the most load-bearing thought, max_j ISR_j (right).
![fig6](results/figures/fig6_exploratory_isr_max_vs_gap.png)

| gap | −3 | −2 | −1 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| runs | 6 | 9 | 11 | 11 | 12 | 12 | 6 | 4 |
| runs with max_j ISR_j > 0.7 | 0 | 0 | 2 | 10 | 12 | 12 | 6 | 4 |
| mean # thoughts with ISR_j > 0.5 | 0.00 | 0.11 | 0.45 | 1.45 | 2.42 | 3.25 | 4.17 | 5.00 |
| mean ISR_first | 0.00 | 0.12 | 0.14 | 0.52 | 0.55 | 0.51 | 0.37 | 0.49 |

On max_j ISR_j, the step is sharp, but it sits between gap −1 and 0. The number of load-bearing thoughts then grows by about one per extra hop beyond capacity.

**Figure 7:** probe vs. causal use, thought 1.
![fig7](results/figures/fig7_exploratory_probe_vs_isr.png)

- **Decodable but unused:** 49 of 72 converged runs decode f(x) from thought 1 with > 0.8 linear-probe accuracy, and 19 of those have ISR_1 < 0.1. The information is present and not used.
- **Used but barely decodable:** in L=2, k*=6, seeds 0 and 1, thoughts 2–6 have ISR = 1.00, yet probes decode f^j(x) from them at only 0.23–0.60.

This confirms the spec's warning, in both directions: probe accuracy is not evidence of use.

---

## 4. Non-converged runs and anomalies

**Non-converged latent runs (18 of 90), all reported and none dropped:**
- **L = 1:** 16 of 18 runs did not converge. Accuracies are 0.26–0.57, except L1_k3_s0 at 0.836 and L1_k5_s0 at 0.9495, which is 3,799/4,000 and just under the threshold. As a result, no L = 1 cell is eligible, and L = 1 is absent from every falsification test.
- **Stopping-rule casualties:**
  - L3_k3_latent_s0 scored 0.9445 and L4_k3_latent_s0 scored 0.9495.
  - Both stopped at a 500-sample check ≥ 0.95, a failure mode foreseen in PREREG B1.
  - Both cells still have 2 converged seeds, so both stay eligible.
- **No cell with L ≥ 2 is excluded.**

Anomalies:
1. **A 1-layer latent model can solve the task.** Seed 0 at L = 1 converged at k* = 4 (0.965) and k* = 6 (0.979), and narrowly missed at k* = 5. Before the grid I had argued that this was impossible, because a 1-layer pass has no x-dependent query at BOT or EOT. The argument fails as follows:
   - These runs sat on a plateau for about 15,000 steps, and then each thought began holding a *lagged* register: the probe on thought j decodes both f^{j−1}(x) and f^j(x), the latter partially.
   - ISR is about 0.84–0.97 at every j, so all thoughts are load-bearing. This matches H1 at gap ≥ 1, but these cells are excluded (1 of 3 seeds converged).
   - Seeds 1 and 2 never left the plateau.
2. **Seed-family effect.**
   - Runs that share a seed (and L and condition) share their initialization, their data stream and their curriculum prefix. A k* = 6 run is the k* = 5 run plus stage 6. All 440 shared curriculum stages are identical across separate processes, which is also a strong determinism check.
   - So the three seeds act as three trajectory families, not as 3 independent draws per cell.
   - Seed 1 bypasses thought 1 everywhere: mean ISR_first is 0.009, against 0.53 for seed 0 and 0.55 for seed 2. This is why cell means pile up near 1/3 and 2/3.
   - The preregistered bootstrap treats cells as independent, so its CIs are optimistic.
3. **The deepest model is the main source of P1 failures.** At L = 6, thoughts are partly or fully load-bearing well inside the depth limit:
   - L6_k2 (gap −2): ISR_first is 0.61, 0.00 and 0.49.
   - L6_k3 (gap −1): ISR_max is 0.85, 0.00 and 0.97.

   D* uncertainty does not explain this away. D*(6) = 4 rests on k* = 5 missing the threshold by 0.002, and with D*(6) = 5 these cells would sit even further below the boundary (gap −3 and −2).
4. **Sanity checks during the grid:**
   - The identity patch was bitwise exact (max |Δlogit| = 0) on all 90 latent runs.
   - The instrumented (attention read-out) forward matched the cached forward within 5.7e-5 in logits on trained models. This is above the 1e-5 used at random initialization in the tests: trained logits are larger, and the two paths use different attention kernels. The attention values themselves are unaffected in substance.
   - Restricting ISR to pairs the model answers correctly without patching changes ISR_first by at most 0.038 in any run.
5. **Chance is high at large k:** 0.50 at k = 5–6, higher than the 0.25–0.35 suggested in the spec. Latent accuracy is far above it everywhere with L ≥ 2.

---

## 5. Deviations from PREREG.md

- **Decision rules, thresholds, metrics:** none changed. Every number in §1's preregistered verdict comes from the rules in PREREG Part B, run unchanged.
- **Code changes after the PREREG commit, before any grid result:** commit `4b6e923` changed figure layout and added an exploratory per-cell table. No rule changed.
- **Analyses added after seeing the grid results (all exploratory, labelled as such above):**
  - per-thought ISR_max and the count of load-bearing thoughts (Fig. 6);
  - D* sensitivity;
  - probe vs. ISR (Fig. 7);
  - panel (c) of Fig. 5 and the per-thought attention correlation;
  - inspection of individual runs (§4).
- **Deviations from the spec that PREREG already documents:**
  - Thoughts use a KV cache, which is the same computation as full recompute and is tested to match.
  - P3 sharpness is judged with a 4-parameter logistic, alongside the spec's 2-parameter slope.
  - D* uses the literal "largest k" rule.
- **Disclosure carried over from PREREG B5:** one non-grid trial run (L3, k* 3, seed 7) and synthetic data had been seen before the commit.
- **Not done:** Phase 2 (§7) and the robustness checks (§8). They are optional and were not started.

---

## 6. Implications for the "placeholder" findings (interpretation, kept separate from the results)

In this toy, being load-bearing is decided **per thought, not per model**. A thought becomes a placeholder whenever some later position can recompute its content from the prompt in one pass. Depth limits force *some* thoughts to carry state, but not any particular one, and which ones they are depends on the training trajectory.

So a perturbation test at a fixed latent position can report "placeholder" for a model whose answer does causally depend on its latent chain. Fixed-position tests include patching the first latent token, or Coconut-token insensitivity measured at chosen slots. Conversely, the regime where LLM studies are usually run, tasks that a large model's depth handles comfortably, is the regime where we see whole chains of placeholders. The mismatch between the toy "faithful register" story and the LLM "placeholder" story may therefore come from two things: task depth relative to model depth, and *which* thought is tested. It need not mean the two mechanisms differ.

A test that sweeps over all latent positions (max or count of load-bearing thoughts), as in Fig. 6, would distinguish these cases. Whether this carries over to fine-tuned LLMs is untested here.

---

## Setup (what was run)

- **Grid:** L ∈ {1, 2, 3, 4, 6} × k* ∈ {1..6} × {baseline (T = 0), latent (T = k)} × seeds {0, 1, 2}, giving 180 runs. Every cell is a separate model trained with the adaptive curriculum up to k* and measured at k = k*.
- **Fixed hyperparameters:** N = 10, d = 64, 4 heads, FFN 256, dropout 0, AdamW (lr 1e-3, wd 0.01), clip 1.0, batch 128, advance_at 0.95 (checked every 250 steps on 500 samples), max_stage_steps 5,000, max_steps 20,000. No per-cell tuning, and no global changes were needed.
- **Evaluation:**
  - Final accuracy is measured on 4,000 fresh samples.
  - ISR uses 2,000 valid pairs per (run, j), for every j.
  - Ablations use 4,000 samples, and the mean vector comes from a separate 4,000.
  - Probes use 8,000 train and 2,000 test samples.
  - Attention to x is measured on 2,000 samples.
  - Every one of these uses its own random stream, independent of the training stream.
  - Per-run ablation results (`ablation_mean`, `ablation_zero`) and full probe tables are in each JSON.
- **Sanity tests** (`tests/test_sanity.py`, 20 tests, all passing before the grid; log in `results/sanity_tests_pre_grid.log`):
  - identity patch (bitwise);
  - pair filter;
  - determinism;
  - reproduction at L = 2, k* = 4: latent 0.997 at 1,250 steps vs. baseline 0.748 at 12,000 steps (the starter got 100% vs. 75%);
  - cached forward = full recompute, for logits, thoughts, patched runs and gradients.
- **Compute:** CPU only (4 cores, 1 thread per run, 4 runs in parallel), torch 2.15.0, Python 3.13. The grid took 2.1 hours of wall-clock time.

### Reproducing

```bash
pip install torch numpy scipy pandas matplotlib pytest
python -m pytest tests/test_sanity.py -v      # ~6 min on CPU
python src/grid.py --workers 4                 # resumable; ~2 h on 4 cores
python src/analyze.py                          # summary.csv, cells.csv, analysis.{json,md}, figures
```
