"""Synthetic checks of the R5 decision rules (written before any R5 run exists)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import analyze_r5 as A  # noqa: E402
import grid_r5 as G  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R4 = os.path.join(ROOT, "results_r4")


def test_status_and_isr_any():
    assert A.status(0.71) == "use" and A.status(0.29) == "bypass" and A.status(0.5) == "middle"
    assert A.status(0.99, converged=False) == "not_converged"
    assert A.isr_any({"1": 0.2, "2": 0.8}) == 0.8
    assert A.isr_any({"1": {"isr": 0.9, "outcomes": {}}}) == 0.9


def test_mcnemar_and_wilson():
    assert A.mcnemar_one_sided(6, 0) == pytest.approx(1 / 64)
    assert A.mcnemar_one_sided(0, 0) == 1.0
    lo, hi = A.wilson(73, 180)
    assert lo == pytest.approx(0.34, abs=0.01) and hi == pytest.approx(0.48, abs=0.01)


def _init_mat(rng, n=5):
    rows = rng.permutation([0, 0, 1, 1, 1])
    return np.repeat(np.array(rows, float)[:, None], n, 1)


def test_eta_sq_extremes():
    M = _init_mat(np.random.default_rng(0))
    ei, ed = A.eta_sq([M])
    assert ei == pytest.approx(1.0) and ed == pytest.approx(0.0)
    ei, ed = A.eta_sq([M.T])
    assert ei == pytest.approx(0.0) and ed == pytest.approx(1.0)
    M2 = M.copy()
    M2[0, 0] = np.nan
    ei, _ = A.eta_sq([M2])
    assert ei == pytest.approx(1.0)


def test_shuffle_within_keeps_margins():
    rng = np.random.default_rng(1)
    M = rng.integers(0, 2, (6, 6)).astype(float)
    M[2, 3] = np.nan
    S = A._shuffle_within(M, 0, rng)
    assert np.array_equal(np.isnan(S), np.isnan(M))
    assert np.allclose(np.nansum(S, 0), np.nansum(M, 0))            # column (data) margins kept
    S = A._shuffle_within(M, 1, rng)
    assert np.allclose(np.nansum(S, 1), np.nansum(M, 1))            # row (init) margins kept


def test_decide_A_categories():
    rng = np.random.default_rng(2)
    init = [_init_mat(rng) for _ in range(3)]
    r = A.perm_test(init, n_perm=300)
    assert A.decide_A(r, 75, 3) == "initialisation decides"
    r = A.perm_test([M.T for M in init], n_perm=300)
    assert A.decide_A(r, 75, 3) == "data order decides"
    both = []
    for _ in range(3):
        a, b = rng.permutation([0, 0, 0, 1, 1]), rng.permutation([0, 0, 0, 1, 1])
        both.append(np.maximum.outer(a, b).astype(float))            # use if init OR data is 'good'
    r = A.perm_test(both, n_perm=300)
    assert A.decide_A(r, 75, 3) == "both matter"
    noise = [rng.integers(0, 2, (5, 5)).astype(float) for _ in range(3)]
    r = A.perm_test(noise, n_perm=300)
    assert r["p_init"] > 0.05 and r["p_data"] > 0.05
    assert A.decide_A(r, 75, 3) == "neither alone"
    assert A.decide_A(r, 54, 3) == "not evaluable" and A.decide_A(r, 75, 1) == "not evaluable"


def test_other_rules():
    assert A.decide_B(2, 16) == "settled" and A.decide_B(3, 16) == "partly settled"
    assert A.decide_B(5, 16) == "not settled" and A.decide_B(0, 11) == "not evaluable"
    assert A.decide_C1(90, 100) == "holds" and A.decide_C1(74, 100) == "fails"
    assert A.decide_C1(80, 100) == "inconclusive" and A.decide_C1(49, 49) == "not evaluable"
    assert A.decide_C2(85, 100) == "split by stage 2" and A.decide_C2(69, 100) == "split later"
    assert A.decide_C2(75, 100) == "inconclusive"
    assert A.decide_D(6, 60, 0.01) == "supported" and A.decide_D(6, 60, 0.2) == "partial"
    assert A.decide_D(18, 60, 0.5) == "falsified" and A.decide_D(10, 60, 0.001) == "partial"
    assert A.decide_D(0, 29, 0.0) == "not evaluable"
    assert A.decide_E(27, 30) == "holds" and A.decide_E(20, 30) == "fails"
    assert A.decide_E(24, 30) == "inconclusive" and A.decide_E(14, 14) == "not evaluable"
    assert A.decide_F(88, 5, 110) == "holds" and A.decide_F(40, 55, 110) == "falsified"
    assert A.decide_F(70, 20, 110) == "inconclusive" and A.decide_F(39, 0, 39) == "not evaluable"
    assert A.j_star({"1": 0.9, "2": 0.9, "3": 0.1}) == 1 and A.j_star({"1": 0.1, "3": 0.95}) == 3
    assert A.readout_class(None) == "unclassified" and A.readout_class(0) == "start node"
    assert A.readout_class(2) == "computed node"


# ---------------------------------------------------------------- end to end on fake R5 outputs
def _isr(k, use):
    return {str(j): (0.98 if (use and j == 1) else 0.01) for j in range(1, k + 1)}


def _log(k, use_from_stage, steps0=250):
    out = []
    for kmax in range(1, k + 1):
        u = use_from_stage is not None and kmax >= use_from_stage
        out.append({"stage_kmax": kmax, "steps": steps0 * kmax, "mastered": True,
                    "isr": {str(j): {"isr": 0.97 if (u and j == 1) else 0.02, "outcomes": {}} for j in range(1, kmax + 1)}})
    return out


def _write(d, r):
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["name"] + ".json"), "w"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(R4, "runs")), reason="needs results_r4")
def test_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    root = str(tmp_path)
    for L, k in G.A_CELLS:                                           # A: initialisation decides
        good = set(rng.choice(G.A_SEEDS, 2, replace=False).tolist())
        for d in G.A_SEEDS:
            for i in G.A_SEEDS:
                u = i in good
                _write(os.path.join(root, "A", "runs"), {
                    "name": f"L{L}_k{k}_latent_s{d}_i{i}", "config": {"L": L, "kstar": k, "cond": "latent", "seed": d},
                    "isr": _isr(k, u), "converged": True, "identity_patch": {"bitwise_equal": True},
                    "curriculum_log": _log(k, 2 if u else None, 200 if u else 300)})
    R4runs = A.r4_runs(R4)
    for L, k in G.B_CELLS:                                           # B: replay R4 snapshot, nothing changes
        us, bs = G.b_seeds(L, k, R4)
        for s in us + bs:
            r4 = R4runs[(L, k, "latent", s)]
            _write(os.path.join(root, "B", "runs"), {
                "name": f"L{L}_k{k}_latent_s{s}_long", "config": {"L": L, "kstar": k, "cond": "latent", "seed": s},
                "snapshot": r4["snapshot"], "isr": r4["isr"], "converged": True, "acc_at_kstar": 1.0,
                "extra_isr_log": [{"isr": {j: {"isr": v} for j, v in r4["isr"].items()}}] * 4,
                "curriculum_log": [{"steps": r4["snapshot"]["curriculum_steps"], "stage_kmax": k, "mastered": True}],
                "identity_patch": {"bitwise_equal": True}})
    for L, k in G.D_CELLS:                                           # D: warm runs all bypass
        for s in G.D_SEEDS:
            _write(os.path.join(root, "D", "runs"), {
                "name": f"L{L}_k{k}_latent_s{s}_warm", "config": {"L": L, "kstar": k, "cond": "latent", "seed": s},
                "isr": _isr(k, False), "converged": True, "curriculum_log": _log(k, None),
                "snapshot": {"converged": True, "isr_max": 0.01}, "warm_start_acc": {"T0": 1.0, "Tk": 0.3},
                "identity_patch": {"bitwise_equal": True}})
    for L, k in G.E_CELLS:                                           # E: weak baselines, latent always uses
        for s in G.E_SEEDS:
            _write(os.path.join(root, "E", "runs"), {
                "name": f"L{L}_k{k}_baseline_s{s}", "config": {"L": L, "kstar": k, "cond": "baseline", "seed": s},
                "acc_at_kstar": 0.8, "snapshot": {"acc_at_kstar": 0.75}, "converged": False, "curriculum_log": []})
            _write(os.path.join(root, "E", "runs"), {
                "name": f"L{L}_k{k}_latent_s{s}", "config": {"L": L, "kstar": k, "cond": "latent", "seed": s},
                "acc_at_kstar": 1.0, "snapshot": {"acc_at_kstar": 1.0}, "converged": True, "isr": _isr(k, True),
                "curriculum_log": _log(k, 2), "identity_patch": {"bitwise_equal": True}})
    for key, r4 in R4runs.items():                                   # F: users read a computed node
        if key[2] != "latent":
            continue
        L, k, _, s = key
        _write(os.path.join(root, "F_cross_r4"), {
            "name": r4["name"], "config": r4["config"], "reload_exact": True,
            "isr_cross": {j: {"m_hat": int(j), "shares": {"A": 0.0 if v > 0.7 else 1.0}} for j, v in r4["isr"].items()}})
    res = A.analyze(root, R4)
    assert res["checks"]["runs"]["A"] == {"expected": 75, "found": 75}
    assert res["checks"]["runs"]["D"] == {"expected": 36, "found": 36}
    assert res["A"]["verdict"] == "initialisation decides"
    assert res["A"]["S5_curriculum"]["holds"]
    assert res["B"]["verdict"] == "settled" and res["B"]["determinism_matches_r4"] == "16/16"
    assert res["C"]["C1_verdict"] == "holds" and res["C"]["C2_verdict"] == "split by stage 2"
    assert res["D"]["verdict"] == "supported"
    assert res["E"]["verdict"] == "holds" and res["E"]["cells"]["L2k3"]["zone"] == "B"
    assert res["F"]["verdict"] == "holds" and res["F"]["n_users"] == 110
    assert res["F"]["without_L4k3"]["n_users"] == 110 - 7 and res["F"]["without_L4k3"]["verdict"] == "holds"
    assert set(res["F_r5_runs_descriptive"]) == {"A", "B", "D", "E"}
