"""Decision-rule tests for src/analyze_r4.py on synthetic run tables (PREREG_R4.md).

Run: python -m pytest tests/test_analyze_r4.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import analyze_r4 as F  # noqa: E402

SEEDS = range(400, 420)
# final-point baseline means: 7 zone-P cells (140 runs), 4 zone-N cells, 1 zone-B cell
BASE = {(2, 2): 1.0, (3, 2): 1.0, (3, 3): 0.996, (4, 2): 1.0, (4, 3): 0.9995, (4, 4): 0.993, (5, 2): 1.0,
        (5, 3): 0.998, (5, 4): 1.0, (6, 2): 1.0, (6, 3): 0.995, (6, 4): 0.985}


def synth(p_final, p_snap=None, base=BASE, seeds=SEEDS, rng_seed=0, snap_drop=0.02, steps_effect=0.0):
    """p_final(b) / p_snap(b): probability that a converged latent run uses a thought at that point.
    steps_effect > 0 makes runs with shorter curricula more likely to use a thought at the snapshot."""
    p_snap = p_snap or p_final
    rng = np.random.default_rng(rng_seed)
    rows = []
    for (L, k), b in base.items():
        noise = rng.normal(0, 0.002, len(seeds)) if b < 1.0 else np.zeros(len(seeds))
        noise -= noise.mean()
        cur = rng.integers(2, 8, len(seeds)) * 250
        for s, nz, cs in zip(seeds, noise, cur):
            common = {"L": L, "kstar": k, "seed": s, "chance": 0.3, "reached_final_stage": True,
                      "curriculum_steps": int(cs), "steps": int(cs) + 3000}
            rows.append({**common, "name": f"L{L}_k{k}_baseline_s{s}", "cond": "baseline", "acc": b + nz,
                         "snap_acc": b + nz - snap_drop, "converged": True, "snap_converged": True,
                         "identity_patch_maxdiff": np.nan})
            z = (cs - np.median(cur)) / 1000.0
            ps = np.clip(p_snap(b) - steps_effect * z, 0, 1)
            us = rng.uniform() < ps
            uf = rng.uniform() < p_final(b)
            v_s = float(rng.uniform(0.9, 1.0) if us else rng.uniform(0.0, 0.05))
            v_f = float(rng.uniform(0.9, 1.0) if uf else rng.uniform(0.0, 0.05))
            rows.append({**common, "name": f"L{L}_k{k}_latent_s{s}", "cond": "latent", "acc": 0.99, "snap_acc": 0.97,
                         "converged": True, "snap_converged": True, "isr_max": v_f, "snap_isr_max": v_s,
                         "identity_patch_maxdiff": 0.0})
    return pd.DataFrame(rows)


def run(df, r3=None, n_boot=100):
    res, lat, base, d = F.evaluate(df, r3, n_boot)
    return res, lat, base, d


def test_zones_and_cells():
    assert [F.zone_of(b) for b in (1.0, 0.999, 0.99899, 0.99, 0.98999)] == ["P", "P", "N", "N", "B"]
    _, lat, _, _ = run(synth(lambda b: 0.0))
    assert (lat.zone == "P").sum() == 140 and lat.groupby(["L", "kstar"]).ngroups == 12


def test_bypass_world_supported():
    res, *_ = run(synth(lambda b: 0.0 if b >= 0.999 else 0.5))
    pr = res["primary"]
    assert pr["A1"] == "holds" and pr["KA"] == "not triggered" and pr["verdict"] == "supported"
    assert pr["n_P_cells"] == 7


def test_heavy_use_in_zone_p_falsified():
    res, *_ = run(synth(lambda b: 0.35))
    assert res["primary"]["KA"] == "TRIGGERED" and res["primary"]["verdict"] == "falsified"


def test_mild_use_in_zone_p_partial():
    res, *_ = run(synth(lambda b: 0.15 if b >= 0.999 else 0.5, rng_seed=1))
    pr = res["primary"]
    assert 0.10 < pr["P_used"]["frac"] <= 0.20
    assert pr["A1"] == "fails" and pr["KA"] == "not triggered" and pr["verdict"] == "partial"


def test_too_few_zone_p_cells_not_evaluable():
    base = {c: (1.0 if c in [(2, 2), (3, 2)] else 0.995) for c in BASE}
    res, *_ = run(synth(lambda b: 0.0, base=base))
    assert res["primary"]["n_P_cells"] == 2 and res["primary"]["verdict"] == "not evaluable"


def test_s1_graded():
    res, *_ = run(synth(lambda b: min(1.0, (1 - b) * 60)))
    assert res["secondary"]["S1"]["status"] == "holds"
    res, *_ = run(synth(lambda b: max(0.0, 0.9 - (1 - b) * 60)))
    assert res["secondary"]["S1"]["status"] == "fails"


def test_s2_switches():
    res, *_ = run(synth(p_final=lambda b: 0.05, p_snap=lambda b: 0.6))
    assert res["secondary"]["S2"]["outcome"] == "decrease"
    res, *_ = run(synth(p_final=lambda b: 0.6, p_snap=lambda b: 0.05))
    assert res["secondary"]["S2"]["outcome"] == "increase"
    df = synth(lambda b: 0.3)
    df["isr_max"] = df.snap_isr_max                         # identical at both points
    res, *_ = run(df)
    assert res["secondary"]["S2"]["outcome"] == "no detectable change"


def test_s3_uses_snapshot_and_shared_cells_only():
    df = synth(lambda b: 0.0, p_snap=lambda b: min(1.0, (1 - b) * 60))
    r3 = df[df.cond == "latent"].assign(isr_max=lambda d: d.snap_isr_max)   # R3 shares = R4 snapshot shares
    res, *_ = run(df, r3=r3)
    s3 = res["secondary"]["S3"]
    assert s3["status"] == "holds" and s3["n_cells"] == 8 and s3["pearson_r"] > 0.99
    assert run(df, r3=None)[0]["secondary"]["S3"]["status"] == "not evaluable"


def test_s4_training_length():
    res, *_ = run(synth(lambda b: 0.0, p_snap=lambda b: 0.5, steps_effect=0.6))
    assert res["secondary"]["S4"]["status"] == "holds"
    res, *_ = run(synth(lambda b: 0.0, p_snap=lambda b: 0.5, steps_effect=-0.6))
    assert res["secondary"]["S4"]["status"] == "fails"


def test_old_protocol_uses_snapshot_baselines():
    df = synth(lambda b: 0.0, p_snap=lambda b: 0.5, snap_drop=0.02)      # snapshot baselines all < 0.99
    res, lat, base, d = run(df)
    old = F.old_protocol(d, base)
    assert old["n_P"] == 0 and old["verdict"] == "not evaluable"
    assert res["primary"]["n_P"] == 140


def test_median_robustness_differs_with_one_outlier():
    df = synth(lambda b: 0.0)
    i = df[(df.cond == "baseline") & (df.L == 2) & (df.kstar == 2) & (df.seed == 400)].index
    df.loc[i, "acc"] = 0.97                                  # one weak baseline: mean drops below 0.999
    res, lat, base, d = run(df)
    rb = F.robustness(d, base)
    assert "L2k2" not in res["primary"]["zone_P_cells"]
    assert "L2k2" in rb["zones_from_cell_median"]["zone_P_cells"]


def test_only_prereg_cells_used():
    df = synth(lambda b: 0.0)
    extra = df[(df.L == 2) & (df.kstar == 2)].assign(kstar=5, name=lambda d: d.name.str.replace("_k2_", "_k5_"))
    _, lat, _, _ = run(pd.concat([df, extra]))
    assert not ((lat.L == 2) & (lat.kstar == 5)).any()
