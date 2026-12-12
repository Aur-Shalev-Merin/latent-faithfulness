"""R6 decision rules on synthetic data, and an end-to-end run of the analysis on fake R6 outputs set
against the real R4 (and R5 arm D) records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import analyze_r6 as A6  # noqa: E402
import grid_r6 as G  # noqa: E402
from analyze_r5 import isr_any  # noqa: E402

ROOT = os.path.join(HERE, "..")
R4 = os.path.join(ROOT, "results_r4")
R5 = os.path.join(ROOT, "results_r5")


def test_decide_G():
    assert A6.decide_G(29, 29, 1e-6) == "not evaluable"
    assert A6.decide_G(33, 36, 0.001) == "supported"          # 0.917
    assert A6.decide_G(33, 36, 0.06) == "partial"             # share fine, no difference from control
    assert A6.decide_G(25, 36, 0.001) == "falsified"          # 0.694 < 0.70
    assert A6.decide_G(26, 36, 0.001) == "partial"            # 0.722
    assert A6.decide_G(27, 30, 0.01) == "supported"           # exactly 0.90


def test_decide_S6():
    assert A6.decide_S6(29, 29) == "not evaluable"
    assert A6.decide_S6(27, 30) == "holds"
    assert A6.decide_S6(25, 30) == "inconclusive"
    assert A6.decide_S6(22, 30) == "fails"


def test_mcnemar_direction():
    assert A6.mcnemar_one_sided(16, 0) < 1e-4
    assert A6.mcnemar_one_sided(0, 16) == 1.0


def _fake(name, L, k, s, isr1, converged=True, block=False, warm=False):
    T = k
    isr = {str(j): (isr1 if j == 1 else 0.0) for j in range(1, T + 1)}
    r = {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": "latent", "block_start": block},
         "converged": converged, "isr": isr, "identity_patch": {"bitwise_equal": True},
         "curriculum_log": [{"stage_kmax": q, "steps": 250 * q, "isr": {"1": {"isr": isr1 if q == k else 0.0}}}
                            for q in range(1, k + 1)],
         "isr_cross": {str(j): {"m_hat": 1 if isr1 > 0.7 else None} for j in range(1, T + 1)},
         "attn_to_x_maxhead": {"1": {"EOT": 0.0 if isr1 > 0.7 else 0.4}}}
    if warm:
        r["warm_start_acc"] = {"T0": 0.5, "Tk": 0.9, "Tk_blocked": 0.4}
    return r


def _write(root, sub, r):
    d = os.path.join(root, sub, "runs")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["name"] + ".json"), "w"))


def _r4_isr(L, k, s):
    r = json.load(open(os.path.join(R4, "runs", f"L{L}_k{k}_latent_s{s}.json")))
    return isr_any(r["isr"]), r["converged"]


@pytest.mark.skipif(not os.path.isdir(os.path.join(R4, "runs")), reason="needs the R4 records")
@pytest.mark.parametrize("scenario", ["persists", "reverts"])
def test_end_to_end(tmp_path, scenario):
    for L, k in G.CELLS:
        for s in G.SEEDS:
            a4, c4 = _r4_isr(L, k, s)
            _write(tmp_path, "G1", _fake(G.g1_name(L, k, s), L, k, s, 1.0, block=True))
            g2 = 1.0 if scenario == "persists" else a4
            _write(tmp_path, "G2", _fake(G.g2_name(L, k, s), L, k, s, g2, warm=True))
            _write(tmp_path, "H", _fake(G.h_name(L, k, s), L, k, s, a4, converged=c4, warm=True))
    res = A6.analyze(str(tmp_path), R4, R5)
    assert res["checks"]["runs"]["G2"]["found"] == 36 and res["checks"]["G1_block_on"] and res["checks"]["G2_H_block_off"]
    assert res["manipulation"]["G1_converged_and_using"] == "36/36"
    assert res["S6"]["verdict"] == "holds"                    # the control copies R4 exactly here
    h6 = res["H6"]
    assert h6["n_evaluable"] == 36
    if scenario == "persists":
        assert h6["G2_use"] == 36 and h6["verdict"] == "supported"
        assert h6["discordant_H_only"] == 0 and h6["mcnemar_p_one_sided"] < 0.001
        assert res["descriptive"]["G2_users_same_jstar_and_mhat_as_G1"]["same_mhat"] == 36
    else:
        assert h6["G2_use"] == h6["H_use_same_seeds"] and h6["verdict"] == "falsified"
    assert res["descriptive"]["use_total"]["D"] == 2           # real R5 arm D records
