"""Decision-rule tests for src/analyze_r1.py on synthetic run tables (PREREG_R1.md).

Run: python -m pytest tests/test_analyze_r1.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import analyze_r1 as R  # noqa: E402

DSTAR = {2: 2, 3: 3, 4: 4, 6: 4}


def synth(isr_any_fn, seeds=range(100, 106), dstar=DSTAR, noise=0.03, rng_seed=0, conv_rate=1.0, base_drop=0.2):
    """Baseline acc = 1 for k* <= D*(L), 1 - base_drop beyond; latent runs with ISR_any = isr_any_fn(gap)."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for L in R.LAYERS:
        for k in R.KS:
            gap = k - dstar[L]
            for s in seeds:
                rows.append({"name": f"L{L}_k{k}_baseline_s{s}", "L": L, "kstar": k, "cond": "baseline", "seed": s,
                             "acc": 1.0 if k <= dstar[L] else 1.0 - base_drop, "chance": 0.3, "converged": k <= dstar[L],
                             "steps": 1000, "reached_final_stage": True, "identity_patch_maxdiff": np.nan})
                v = float(np.clip(isr_any_fn(gap) + rng.normal(0, noise), 0, 1))
                isr = [rng.uniform(0, 0.05) for _ in range(k)]
                isr[int(rng.integers(0, k))] = v               # one thought (random index) carries the chain
                row = {"name": f"L{L}_k{k}_latent_s{s}", "L": L, "kstar": k, "cond": "latent", "seed": s,
                       "acc": 0.99, "chance": 0.3, "converged": bool(rng.uniform() < conv_rate), "steps": 1000,
                       "reached_final_stage": True, "isr_first": isr[0], "isr_max": max(isr),
                       "n_load_bearing": int(sum(x > 0.5 for x in isr)), "probe_t1_hop1": 0.9,
                       "identity_patch_maxdiff": 0.0}
                row["frac_load_bearing"] = row["n_load_bearing"] / k
                for j in range(1, k + 1):
                    row[f"isr_j{j}"] = isr[j - 1]
                for j in range(1, k):
                    row[f"attn_x_t{j}_maxL"] = 0.5 - 0.4 * isr[j - 1] + rng.normal(0, 0.05)
                rows.append(row)
    return pd.DataFrame(rows)


def run(df, n_boot=200):
    res, _ = R.evaluate(df, n_boot)
    return res


def test_dstar_estimation():
    assert R.estimate_dstar(synth(lambda g: 1.0)) == DSTAR
    assert R.estimate_dstar(synth(lambda g: 1.0, dstar={2: 0, 3: 1, 4: 6, 6: 5})) == {2: 0, 3: 1, 4: 6, 6: 5}


def test_predicted_step_replicates():
    res = run(synth(lambda g: 1.0 if g >= 0 else 0.0))
    assert res["primary"]["verdict"] == "replicates"
    assert res["R3"]["status"] == "holds"
    assert -1.0 <= res["R3"]["m"] <= 0.0


def test_phase1_h1_boundary_does_not_replicate():
    """Step between gap 0 and 1 (the original H1 boundary): gap-0 runs not load-bearing -> R1 fails, R3 fails."""
    res = run(synth(lambda g: 1.0 if g >= 1 else 0.0))
    assert res["primary"]["R1"] == "fails"
    assert res["primary"]["verdict"] in ("partial", "falsified")
    assert res["R3"]["status"] == "fails"


def test_null_is_not_replication():
    rng = np.random.default_rng(5)
    res = run(synth(lambda g: rng.uniform(), noise=0))
    assert res["primary"]["verdict"] != "replicates"
    assert res["R3"]["status"] == "fails"


def test_reversed_is_falsified():
    res = run(synth(lambda g: 0.0 if g >= 0 else 1.0))
    assert res["primary"]["G1"] == "TRIGGERED" and res["primary"]["G2"] == "TRIGGERED"
    assert res["primary"]["verdict"] == "falsified"


def test_all_load_bearing_triggers_g1_only():
    res = run(synth(lambda g: 1.0))
    assert res["primary"]["G1"] == "TRIGGERED" and res["primary"]["G2"] == "not triggered"
    assert res["primary"]["verdict"] == "falsified"


def test_graded_ramp_fails_sharpness():
    res = run(synth(lambda g: float(np.clip(0.5 + 0.12 * g, 0, 1)), noise=0.02))
    assert res["R3"]["status"] == "fails"


def test_too_few_runs_not_evaluable():
    res = run(synth(lambda g: 1.0 if g >= 0 else 0.0, seeds=[100]), n_boot=50)
    assert res["primary"]["verdict"] == "not evaluable"        # 9 gap<=-1 runs < 10


def test_nonconverged_runs_excluded():
    df = synth(lambda g: 1.0 if g >= 0 else 0.0, conv_rate=0.7, rng_seed=3)
    lat = R.converged_latent(df, DSTAR)
    assert lat.converged.all() and len(lat) == int(df[(df.cond == "latent")].converged.sum())


def test_secondary_rules():
    res = run(synth(lambda g: 1.0 if g >= 0 else 0.0))
    sec = res["secondary"]
    assert sec["S2"]["status"] == "holds" and sec["S2"]["pearson_r"] < -0.3
    assert sec["S3"]["status"] == "holds"                    # probe 0.9 and ISR_1 ~ 0 by construction
    assert sec["S1"]["status"] == "holds"                    # first thought bypassed by construction
    # S4: exactly one thought is load-bearing, so the share 1/k* falls with gap -> fails
    assert sec["S4"]["status"] == "fails"
