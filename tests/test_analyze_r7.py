"""R7 decision rules on synthetic data, and an end-to-end run of the analysis on fake R7 outputs set
against the real R4, R5 (arm D) and R6 records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import analyze_r7 as A7  # noqa: E402
import grid_r7 as G  # noqa: E402
from analyze_r5 import isr_any  # noqa: E402

ROOT = os.path.join(HERE, "..")
R4 = os.path.join(ROOT, "results_r4")
R5 = os.path.join(ROOT, "results_r5")
R6 = os.path.join(ROOT, "results_r6")


def test_decide_H7a():
    assert A7.decide_H7a(36, 0, 29, 1e-9) == "not evaluable"
    assert A7.decide_H7a(30, 12, 36, 1e-4) == "supported"      # difference 0.50
    assert A7.decide_H7a(30, 13, 36, 1e-4) == "partial"        # 0.47
    assert A7.decide_H7a(30, 12, 36, 0.06) == "partial"        # large difference, not significant
    assert A7.decide_H7a(20, 15, 36, 0.06) == "falsified"      # 0.14 < 0.15
    assert A7.decide_H7a(10, 20, 36, 1.0) == "falsified"       # reversed
    assert A7.decide_H7a(21, 15, 36, 0.03) == "partial"        # 0.167


def test_decide_H7b():
    assert A7.decide_H7b(30, 20, 29, 1e-6) == "not evaluable"
    assert A7.decide_H7b(30, 20, 36, 0.002) == "supported"
    assert A7.decide_H7b(22, 20, 36, 0.3) == "inconclusive"
    assert A7.decide_H7b(20, 20, 36, 0.6) == "falsified"
    assert A7.decide_H7b(10, 20, 36, 1.0) == "falsified"


def test_decide_S7():
    assert A7.decide_S7(19, 19) == "not evaluable"
    assert A7.decide_S7(4, 20) == "holds"                      # exactly 0.20
    assert A7.decide_S7(3, 20) == "inconclusive"
    assert A7.decide_S7(0, 24) == "fails"
    assert A7.decide_S7(1, 24) == "fails"                       # 0.042 < 0.05
    assert A7.decide_S7(2, 40) == "inconclusive"                # exactly 0.05


def test_mixed_ok():
    assert A7.mixed_ok({"mix_check": {"erase": 0.95, "block": 1.0}})
    assert not A7.mixed_ok({"mix_check": {"erase": 0.949, "block": 1.0}})
    assert not A7.mixed_ok({"mix_check": {"erase": 1.0, "block": 0.9}})
    assert not A7.mixed_ok(None)


def test_trajectory():
    log = [{"acc": 0.5, "isr": {"1": 0.9}}, {"acc": 0.97, "isr": {"1": 0.1, "2": 0.2}}, {"acc": 1.0, "isr": {"1": 0.8}}]
    assert A7.trajectory(log) == ["not_converged", "bypass", "use"]


def _fake(name, L, k, s, isr1, converged=True, cond="latent", mix=False, nocur="", warm=False, acc=1.0,
          mix_check=(1.0, 1.0)):
    r = {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": cond, "block_start": False,
                                  "mix_routes": mix, "no_curriculum": nocur},
         "converged": converged, "acc_at_kstar": acc,
         "curriculum_log": [{"stage_kmax": k, "steps": 1000, "mastered": converged}] if nocur else
         [{"stage_kmax": q, "steps": 250 * q, "mastered": True} for q in range(1, k + 1)]}
    if cond == "latent":
        r.update({"isr": {str(j): (isr1 if j == 1 else 0.0) for j in range(1, k + 1)},
                  "identity_patch": {"bitwise_equal": True},
                  "isr_cross": {str(j): {"m_hat": 1 if isr1 > 0.7 else None} for j in range(1, k + 1)},
                  "attn_to_x_maxhead": {"1": {"EOT": 0.0 if isr1 > 0.7 else 0.4}}})
    if nocur and cond == "latent":
        r["main_isr_log"] = [{"step": 1000, "acc": 0.5, "isr": {"1": 0.0}}, {"step": 2000, "acc": 1.0, "isr": {"1": isr1}}]
    if mix:
        r["mix_check"] = {"erase": mix_check[0], "block": mix_check[1]}
    if warm:
        r["warm_start_acc"] = {"T0": 0.5, "Tk": 0.9, "Tk_blocked": 0.9, "Tk_erased": 0.9}
    return r


def _write(root, sub, r):
    d = os.path.join(root, sub, "runs")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["name"] + ".json"), "w"))


def _r4(L, k, s):
    r = json.load(open(os.path.join(R4, "runs", f"L{L}_k{k}_latent_s{s}.json")))
    return isr_any(r["isr"]), r["converged"]


@pytest.mark.skipif(not os.path.isdir(os.path.join(R6, "G2", "runs")), reason="needs the R4-R6 records")
@pytest.mark.parametrize("scenario", ["history", "reset"])
def test_end_to_end(tmp_path, scenario):
    for L, k in G.CELLS:
        for s in G.SEEDS:
            a4, c4 = _r4(L, k, s)
            _write(tmp_path, "I", _fake(G.i_name(L, k, s), L, k, s, 1.0 if scenario == "history" else a4,
                                        converged=c4, nocur="fixed"))
            _write(tmp_path, "IB", _fake(G.i_name(L, k, s, "baseline"), L, k, s, None, cond="baseline", nocur="fixed"))
            for sp in G.STARTS:
                fail = sp == "D" and s == 411                 # one direct-first mixed phase fails its check
                _write(tmp_path, f"J{sp}1", _fake(G.j1_name(L, k, s, sp), L, k, s, 0.5, mix=True,
                                                  mix_check=(0.9, 1.0) if fail else (1.0, 1.0)))
                use = {"history": {"T": 1.0, "D": 0.0, "S": 0.5}, "reset": {"T": 1.0, "D": 1.0, "S": 1.0}}[scenario][sp]
                _write(tmp_path, f"J{sp}2", _fake(G.j2_name(L, k, s, sp), L, k, s, use, warm=True))
    res = A7.analyze(str(tmp_path), R4, R5, R6)
    c = res["checks"]
    assert c["runs"]["JT2"]["found"] == 36 and c["no_curriculum"] and c["mixed_only_in_J1"] and c["block_off_everywhere"]
    assert res["manipulation"]["JD1"]["passed"] == "33/36" and res["manipulation"]["JT1"]["passed"] == "36/36"
    h = res["H7a"]
    assert h["n_evaluable"] == 33 and h["excluded"]["JD1_failed_check"] == 3
    if scenario == "history":
        assert h["JT2_use"] == 33 and h["JD2_use"] == 0 and h["verdict"] == "supported"
        assert res["H7b"]["verdict"] == "supported"           # every I run uses a thought, R4 20/36
    else:
        assert h["difference"] == 0 and h["verdict"] == "falsified"
        assert res["H7b"]["verdict"] == "falsified"           # I copies R4 exactly
    assert res["H7b"]["R4_use"] == 20 and res["H7b"]["n_evaluable"] == 36
    assert res["S7"]["n"] == 36 and all(v["solved"] for v in res["S7"]["no_thought_accuracy_by_cell"].values())
    d = res["descriptive"]["use_total"]
    assert d["D"] == 2 and d["H"] == 21 and d["G2"] == 36 and d["R4"] == 20       # real R5 and R6 records
    assert res["descriptive"]["I_first_converged_status_to_final"]
