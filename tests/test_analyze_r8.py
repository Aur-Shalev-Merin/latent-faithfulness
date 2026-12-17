"""R8 decision rules on synthetic data, and an end-to-end run of the analysis on fake R8 outputs set against
the real R4, R5 (arm E) and R7 (arm I) records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import analyze_r8 as A8  # noqa: E402
import grid_r8 as G  # noqa: E402
from analyze_r5 import isr_any  # noqa: E402

ROOT = os.path.join(HERE, "..")
R4 = os.path.join(ROOT, "results_r4")
R5 = os.path.join(ROOT, "results_r5")
R7 = os.path.join(ROOT, "results_r7")


def test_cell_class():
    assert A8.cell_class([1.0] * 11, 12) == "incomplete"
    assert A8.cell_class([1.0] * 12, 12) == "solved"
    assert A8.cell_class([0.999] * 12, 12) == "solved"
    assert A8.cell_class([0.995] * 12, 12) == "nearly_solved"
    assert A8.cell_class([0.99] * 12, 12) == "nearly_solved"
    assert A8.cell_class([0.98] * 12, 12) == "unsolved"


def test_decide_H8a():
    assert A8.decide_H8a(19, 19) == "not evaluable"
    assert A8.decide_H8a(18, 20) == "supported"                  # exactly 0.90
    assert A8.decide_H8a(17, 20) == "partial"                    # 0.85
    assert A8.decide_H8a(14, 20) == "partial"                    # exactly 0.70
    assert A8.decide_H8a(13, 20) == "falsified"                  # 0.65
    assert A8.decide_H8a(0, 36) == "falsified"


def test_decide_S8():
    assert A8.decide_S8(29, 29) == "not evaluable"
    assert A8.decide_S8(29, 36) == "learned"                     # 0.806
    assert A8.decide_S8(28, 36) == "partly learned"              # 0.778
    assert A8.decide_S8(18, 36) == "partly learned"              # exactly 0.50
    assert A8.decide_S8(17, 36) == "not learned"


def test_decide_H8b():
    assert A8.decide_H8b(20, 29, 1e-6) == "not evaluable"
    assert A8.decide_H8b(11, 36, 0.001) == "mixture enough"      # 0.306
    assert A8.decide_H8b(10, 36, 0.001) == "partial"             # 0.278
    assert A8.decide_H8b(20, 36, 0.06) == "partial"              # large share, not significant against I
    assert A8.decide_H8b(4, 36, 0.06) == "partial"               # 0.111
    assert A8.decide_H8b(3, 36, 0.125) == "stages needed"        # 0.083
    assert A8.decide_H8b(0, 36, 1.0) == "stages needed"


def test_log_helpers():
    log = [{"step": 250, "acc": 0.5, "isr": {"1": 0.9}}, {"step": 500, "acc": 0.97, "isr": {"1": 0.1}},
           {"step": 750, "acc": 1.0, "isr": {"1": 0.8}}]
    assert A8.first_use_step(log) == 250
    assert A8.first_converged_status(log) == "bypass"
    assert A8.first_use_step(log[1:2]) is None
    assert A8.first_converged_status(log[:1]) == "never_converged"


def _fake(name, L, k, s, isr1, converged=True, cond="latent", nocur="fixed", acc=1.0):
    r = {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": cond, "block_start": False,
                                  "mix_routes": False, "no_curriculum": nocur},
         "converged": converged, "acc_at_kstar": acc,
         "curriculum_log": [{"stage_kmax": k, "steps": 750, "mastered": converged}]}
    if cond == "latent":
        r.update({"isr": {str(j): (isr1 if j == 1 else 0.0) for j in range(1, k + 1)},
                  "identity_patch": {"bitwise_equal": True},
                  "isr_cross": {str(j): {"m_hat": 1 if isr1 > 0.7 else None} for j in range(1, k + 1)},
                  "attn_to_x_maxhead": {"1": {"EOT": 0.1 if isr1 > 0.7 else 0.9}},
                  "main_isr_log": [{"step": 250, "acc": 0.5, "isr": {"1": 0.2}},
                                   {"step": 500, "acc": 1.0 if converged else 0.6, "isr": {"1": isr1}}]})
    return r


def _write(root, sub, r):
    d = os.path.join(root, sub, "runs")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["name"] + ".json"), "w"))


def _r4(L, k, s):
    r = json.load(open(os.path.join(R4, "runs", f"L{L}_k{k}_latent_s{s}.json")))
    return isr_any(r["isr"]), r["converged"]


@pytest.mark.skipif(not os.path.isdir(os.path.join(R7, "I", "runs")), reason="needs the R4, R5 and R7 records")
@pytest.mark.parametrize("scenario", ["need", "fail"])
def test_end_to_end(tmp_path, scenario):
    for L, k in G.K_CELLS:
        for s in G.K_SEEDS:
            if scenario == "need":
                kr, kb = _fake(G.k_name(L, k, s), L, k, s, 1.0), 0.8
            else:                                   # half the runs fail to learn; the rest bypass; L2k3 solved
                kr = _fake(G.k_name(L, k, s), L, k, s, 0.0, converged=s % 2 == 0, acc=1.0 if s % 2 == 0 else 0.6)
                kb = 1.0 if (L, k) == (2, 3) else 0.8
            _write(tmp_path, "K", kr)
            _write(tmp_path, "KB", _fake(G.k_name(L, k, s, "baseline"), L, k, s, None, cond="baseline", acc=kb))
    for L, k in G.M_CELLS:
        for s in G.M_SEEDS:
            a4, c4 = _r4(L, k, s)
            _write(tmp_path, "M", _fake(G.m_name(L, k, s), L, k, s, a4 if scenario == "need" else 0.0,
                                        converged=c4, nocur="mix"))
    res = A8.analyze(str(tmp_path), R4, R5, R7)
    c = res["checks"]
    assert c["runs"]["K"]["found"] == 36 and c["runs"]["M"]["found"] == 36
    assert c["single_stage_fixed_K_KB"] and c["single_stage_mix_M"] and c["block_and_mix_off"]
    assert c["identity_patch_bitwise"] == "72/72"
    nd = res["need_without_curriculum"]
    assert nd["L2k4"]["class"] == "unsolved" and nd["L2k3"]["b_R5_E_with_curriculum"] < 0.99     # real R5 E
    h, s8, hb = res["H8a"], res["S8"], res["H8b"]
    assert hb["R4_use"] == 20 and hb["I_use"] == 0 and hb["n_evaluable"] == 36                  # real R4 and R7
    if scenario == "need":
        assert h["n_evaluable"] == 36 and h["verdict"] == "supported"
        assert s8["verdict"] == "learned"
        assert hb["M_use"] == 20 and hb["verdict"] == "mixture enough"
        assert res["descriptive"]["K_vs_R5_E_same_seeds"]["pairs (K|E)"] == {"use|use": 30}   # R5 E: 30/30 use
    else:
        assert nd["L2k3"]["class"] == "solved" and h["cells_unsolved"] == ["L2k4", "L3k4"]
        assert h["n_evaluable"] == 12 and h["verdict"] == "not evaluable"
        assert h["excluded_not_converged_in_unsolved"] == 12
        assert s8["converged"] == 18 and s8["verdict"] == "partly learned"
        assert hb["verdict"] == "stages needed"
        assert res["descriptive"]["K_use_in_cells_not_unsolved"]["L2k3"] == {"bypass": 6, "not_converged": 6}


def test_grid_jobs(tmp_path):
    js = G.jobs(str(tmp_path))
    assert len(js) == 108 and sum(j[0] == "K" for j in js) == sum(j[0] == "KB" for j in js) == sum(j[0] == "M" for j in js) == 36
    for arm, name, argv, _ in js:
        nc = argv[argv.index("--no_curriculum") + 1]
        assert nc == ("mix" if arm == "M" else "fixed")
        assert ("--cond" in argv) and argv[argv.index("--cond") + 1] == ("baseline" if arm == "KB" else "latent")
        assert "--cell_seeded" in argv and argv[argv.index("--extra_steps") + 1] == "3000" and "--extra_lr_decay" in argv
        assert ("--isr_every" in argv) == (arm != "KB")
        assert "--block_start" not in argv and "--mix_routes" not in argv and "--warm_start" not in argv
    assert {int(a[a.index("--seed") + 1]) for arm, _, a, _ in js if arm == "K"} == set(range(600, 612))
