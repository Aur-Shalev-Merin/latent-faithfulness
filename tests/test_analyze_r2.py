"""Decision-rule tests for src/analyze_r2.py on synthetic run tables (PREREG_R2.md).

Run: python -m pytest tests/test_analyze_r2.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import analyze_r2 as Q  # noqa: E402


def default_base(L, k):
    """Baseline accuracy falls with k; deeper models hold up longer. Gives S, M and F cells."""
    cap = {2: 1.5, 3: 2.5, 4: 3.0, 5: 3.5, 6: 4.0}[L]
    return float(np.clip(1.0 - 0.06 * max(0.0, k - cap) ** 1.5 - (0.02 if k > cap - 0.6 else 0.0), 0.4, 1.0))


def synth(use_fn, base_fn=default_base, seeds=range(200, 206), noise=0.03, rng_seed=0, conv_rate=1.0):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for L in Q.LAYERS:
        for k in Q.KS:
            b = base_fn(L, k)
            for s in seeds:
                rows.append({"name": f"L{L}_k{k}_baseline_s{s}", "L": L, "kstar": k, "cond": "baseline", "seed": s,
                             "acc": b, "chance": 0.3, "converged": b >= 0.95, "steps": 1000,
                             "reached_final_stage": True, "identity_patch_maxdiff": np.nan})
                v = float(np.clip(use_fn(b, L, k) + rng.normal(0, noise), 0, 1))
                isr = [rng.uniform(0, 0.05) for _ in range(k)]
                n_lb = 1 if b >= 0.95 else max(1, int(round(k * min(1.0, 0.3 + (1 - b) * 3))))
                for j in rng.choice(k, size=min(n_lb, k), replace=False):
                    isr[j] = v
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


def margin(b, L, k):
    return 0.0 if b >= Q.MARGIN_T else 1.0


def run(df, n_boot=150):
    res, lat, _ = Q.evaluate(df, n_boot)
    return res, lat


def test_zone_assignment():
    assert (Q.zone_of(1.0), Q.zone_of(0.99), Q.zone_of(0.9899), Q.zone_of(0.95), Q.zone_of(0.9499)) == ("S", "S", "M", "M", "F")
    _, lat = run(synth(margin))
    assert set(lat.zone) == {"S", "M", "F"}


def test_margin_world_supported():
    res, _ = run(synth(margin))
    assert res["primary"]["verdict"] == "supported"
    assert res["secondary"]["T5"]["Q1"]["status"] == "holds" and res["secondary"]["T5"]["Q2"]["status"] == "holds"


def test_reversed_world_falsified():
    res, _ = run(synth(lambda b, L, k: 1.0 - margin(b, L, k)))
    assert res["primary"]["K1"] == "TRIGGERED" and res["primary"]["K2"] == "TRIGGERED"
    assert res["primary"]["verdict"] == "falsified"


def test_always_used_world_falsified_by_k1_only():
    res, _ = run(synth(lambda b, L, k: 1.0))
    assert res["primary"]["K1"] == "TRIGGERED" and res["primary"]["K2"] == "not triggered"
    assert res["primary"]["verdict"] == "falsified"


def test_null_world_not_supported():
    rng = np.random.default_rng(9)
    res, _ = run(synth(lambda b, L, k: rng.uniform(), noise=0))
    assert res["primary"]["verdict"] in ("partial", "falsified")


def test_too_few_runs_not_evaluable():
    res, _ = run(synth(margin, seeds=[200]), n_boot=30)
    assert res["primary"]["n_S"] < Q.MIN_ZONE or res["primary"]["n_F"] < Q.MIN_ZONE
    assert res["primary"]["verdict"] == "not evaluable"


def test_t6_prefers_the_rule_that_matches():
    """World where thought use tracks the margin, but D* (0.95 rule) labels some near-perfect cells gap 0."""
    res, _ = run(synth(margin))
    t6 = res["secondary"]["T6"]
    assert t6["margin_rule_agreement"] >= 0.95
    assert t6["status"] == "holds"
    # world where thought use tracks gap >= 0 exactly: the gap rule wins
    df = synth(lambda b, L, k: 1.0)
    dstar = Q.estimate_dstar(df)
    lat_mask = df.cond == "latent"
    gap = df.kstar - df.L.map(dstar)
    df.loc[lat_mask & (gap < 0), "isr_max"] = 0.0
    df.loc[lat_mask & (gap >= 0), "isr_max"] = 1.0
    res2, _ = run(df)
    assert res2["secondary"]["T6"]["gap_rule_agreement"] == 1.0


def test_secondary_rules():
    res, _ = run(synth(margin))
    sec = res["secondary"]
    assert sec["T2"]["status"] == "holds"
    assert sec["T3"]["status"] == "holds"
    assert sec["T4"]["status"] == "holds"         # n_lb grows with baseline error by construction
