"""Decision-rule tests for src/analyze_r3.py on synthetic run tables (PREREG_R3.md).

Run: python -m pytest tests/test_analyze_r3.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import analyze_r3 as T  # noqa: E402

SEEDS = range(300, 320)
# 7 zone-P cells (140 runs), 5 zone-N cells (100 runs), 1 zone-B cell
BASE = {(2, 1): 1.0, (3, 1): 1.0, (3, 2): 0.995, (4, 1): 1.0, (4, 2): 0.9995, (4, 3): 0.993, (5, 1): 1.0,
        (5, 2): 0.996, (5, 3): 0.992, (6, 1): 1.0, (6, 2): 1.0, (6, 3): 0.991, (6, 4): 0.98}


def synth(p_use, base=BASE, seeds=SEEDS, rng_seed=0, twin_effect=0.0, conv_rate=1.0):
    """p_use(b) = probability that a converged latent run uses a thought (ISR_any ~ 1, else ~ 0).
    twin_effect > 0 makes runs whose twin baseline is above its cell mean more likely to use a thought."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for (L, k), b in base.items():
        noise = rng.normal(0, 0.002, len(seeds)) if b < 1.0 else np.zeros(len(seeds))
        noise -= noise.mean()                                  # cell mean stays exactly b
        for s, nz in zip(seeds, noise):
            rows.append({"name": f"L{L}_k{k}_baseline_s{s}", "L": L, "kstar": k, "cond": "baseline", "seed": s,
                         "acc": b + nz, "chance": 0.3, "converged": True, "steps": 500, "reached_final_stage": True,
                         "identity_patch_maxdiff": np.nan})
            p = np.clip(p_use(b) + twin_effect * np.sign(nz), 0, 1)
            v = float(rng.uniform(0.9, 1.0) if rng.uniform() < p else rng.uniform(0.0, 0.05))
            rows.append({"name": f"L{L}_k{k}_latent_s{s}", "L": L, "kstar": k, "cond": "latent", "seed": s,
                         "acc": 0.99, "chance": 0.3, "converged": bool(rng.uniform() < conv_rate), "steps": 500,
                         "reached_final_stage": True, "isr_max": v, "isr_first": v, "n_load_bearing": int(v > 0.5),
                         "identity_patch_maxdiff": 0.0})
    return pd.DataFrame(rows)


def sharp(b):
    return 0.0 if b >= 0.999 else (0.3 if b >= 0.99 else 0.8)


def run(df, prior=None, n_boot=100):
    res, lat, base, _ = T.evaluate(df, prior, n_boot)
    return res, lat


def test_zone_assignment():
    assert [T.zone_of(b) for b in (1.0, 0.999, 0.99899, 0.99, 0.98999)] == ["P", "P", "N", "N", "B"]
    _, lat = run(synth(sharp))
    assert set(lat.zone) == {"P", "N", "B"}
    assert (lat.zone == "P").sum() == 140 and (lat.zone == "N").sum() == 100


def test_sharp_world_supported():
    res, _ = run(synth(sharp))
    pr = res["primary"]
    assert pr["A1"] == "holds" and pr["A2"] == "holds" and pr["verdict"] == "supported"
    cb = res["cluster_bootstrap_descriptive"]
    assert cb["ci95"][0] > 0 and cb["n_cells_P"] == 7 and cb["n_cells_N"] == 5


def test_no_difference_world_not_supported():
    res, _ = run(synth(lambda b: 0.03))
    assert res["primary"]["A2"] == "fails"
    assert res["primary"]["verdict"] in ("partial", "falsified")


def test_reversed_world_falsified_by_kb():
    res, _ = run(synth(lambda b: 0.0 if 0.99 <= b < 0.999 else 0.3))
    assert res["primary"]["KB"] == "TRIGGERED" and res["primary"]["verdict"] == "falsified"


def test_perfect_baseline_users_falsify_by_ka():
    res, _ = run(synth(lambda b: 0.3 if b >= 0.99 else 0.8))
    assert res["primary"]["KA"] == "TRIGGERED" and res["primary"]["verdict"] == "falsified"


def test_mild_p_zone_use_is_partial():
    # 10/140 zone-P runs use a thought (this draw): A1 fails (0.93 < 0.95), KA not triggered, A2 holds -> partial
    res, _ = run(synth(lambda b: 0.08 if b >= 0.999 else (0.4 if b >= 0.99 else 0.8), rng_seed=0), n_boot=50)
    pr = res["primary"]
    assert pr["P_used"]["hits"] == 10
    assert pr["A1"] == "fails" and pr["KA"] == "not triggered" and pr["verdict"] == "partial"


def test_too_few_zone_n_runs_not_evaluable():
    base = {c: (1.0 if b >= 0.999 else 0.98) for c, b in BASE.items()}       # no zone-N cells
    res, _ = run(synth(sharp, base=base), n_boot=20)
    assert res["primary"]["n_N"] == 0 and res["primary"]["verdict"] == "not evaluable"


def test_u1_carries_over_prereg_r2_q1():
    res, _ = run(synth(sharp))
    u1 = res["secondary"]["U1"]
    assert u1["Q1_detail"]["n"] == 240 and u1["status"] == "holds"        # 30/240 use: 0.875 bypass >= 0.85


def test_u2_cell_reproducibility():
    df = synth(sharp)
    res, _ = run(df, prior=synth(sharp, rng_seed=1))
    assert res["secondary"]["U2"]["status"] == "holds"
    res, _ = run(df, prior=None)
    assert res["secondary"]["U2"]["status"] == "not evaluable"


def test_u3_twin_effect_detected_and_null_not():
    res, _ = run(synth(lambda b: 0.5 if b < 0.999 else 0.0, twin_effect=0.45))
    assert res["secondary"]["U3"]["status"] == "holds"
    res, _ = run(synth(lambda b: 0.5 if b < 0.999 else 0.0, twin_effect=-0.45))
    assert res["secondary"]["U3"]["status"] == "fails"                     # wrong sign never counts


def test_only_prereg_cells_used():
    df = synth(sharp)
    extra = df[df.L == 2].assign(kstar=5, name=lambda d: d.name.str.replace("_k1_", "_k5_"))
    res, lat = run(pd.concat([df, extra]))
    assert not ((lat.L == 2) & (lat.kstar == 5)).any()
