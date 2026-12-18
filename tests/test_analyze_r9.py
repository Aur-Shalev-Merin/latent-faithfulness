"""R9 decision rules on synthetic data, and an end-to-end run of the analysis on fake R9 outputs set against
the real R4 records (and the R7 and R8 records for the table of every setting trained without the curriculum)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import analyze_r9 as A9  # noqa: E402
import grid_r9 as G  # noqa: E402

ROOT = os.path.join(HERE, "..")
R4 = os.path.join(ROOT, "results_r4")
R7 = os.path.join(ROOT, "results_r7")
R8 = os.path.join(ROOT, "results_r8")


def test_cell_class():
    assert A9.cell_class([1.0] * 19, 20) == "incomplete"
    assert A9.cell_class([0.999] * 20, 20) == "solved"
    assert A9.cell_class([0.9989] * 20, 20) == "nearly_solved"
    assert A9.cell_class([0.99] * 20, 20) == "nearly_solved"
    assert A9.cell_class([0.9899] * 20, 20) == "unsolved"


def test_decide_need_and_H9a():
    assert A9.decide_H9a("solved", 14, 0, 14) == "not evaluable"           # fewer than 15 converged
    assert A9.decide_H9a("nearly_solved", 20, 0, 20) == "not evaluable"    # L2k2 not solved without curriculum
    assert A9.decide_H9a("unsolved", 0, 20, 20) == "not evaluable"
    assert A9.decide_H9a("solved", 18, 2, 20) == "supported"               # exactly 0.90 bypass
    assert A9.decide_H9a("solved", 17, 1, 20) == "partial"                 # 0.85 bypass, 0.05 use, 2 middle
    assert A9.decide_H9a("solved", 16, 4, 20) == "partial"                 # use exactly 0.20
    assert A9.decide_H9a("solved", 15, 5, 20) == "falsified"               # use 0.25
    assert A9.decide_H9a("solved", 0, 20, 20) == "falsified"
    assert A9.decide_H9a("solved", 15, 0, 15) == "supported"


def test_decide_H9b_and_S9():
    assert A9.decide_H9b(80, 0, 80, 1) == "not evaluable"                  # one solved cell only
    assert A9.decide_H9b(29, 0, 29, 2) == "not evaluable"
    assert A9.decide_H9b(36, 4, 40, 2) == "supported"
    assert A9.decide_H9b(30, 9, 40, 3) == "falsified"                      # use 0.225
    assert A9.decide_H9b(33, 6, 40, 2) == "partial"
    assert A9.decide_S9(39, 39) == "not evaluable"
    assert A9.decide_S9(64, 80) == "learned"                               # exactly 0.80
    assert A9.decide_S9(63, 80) == "partly learned"
    assert A9.decide_S9(40, 80) == "partly learned"                        # exactly 0.50
    assert A9.decide_S9(39, 80) == "not learned"


def test_influence_and_bins():
    log = [{"step": 250, "acc": 0.5, "isr": {"1": 0.25}}, {"step": 500, "acc": 0.9, "isr": {"1": 0.4}},
           {"step": 750, "acc": 0.97, "isr": {"1": 0.02}}, {"step": 1000, "acc": 0.94, "isr": {"1": 0.05}}]
    assert A9.influence_over_training(log) == (0.4, 0.05)
    assert A9.influence_over_training(log[:2]) == (0.4, None)
    assert A9.influence_over_training([]) == (None, None)
    assert [A9.swap_bin(x) for x in (0.0, 0.1, 0.3, 0.7, 0.9, 0.95)] == ["<0.1", "0.1-0.3", "0.3-0.7", "0.3-0.7",
                                                                       "0.7-0.9", ">0.9"]


def _fake(name, L, k, s, isr1, converged=True, cond="latent", acc=1.0):
    r = {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": cond, "block_start": False,
                                  "mix_routes": False, "no_curriculum": "fixed"},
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


@pytest.mark.skipif(not os.path.isdir(os.path.join(R4, "runs")), reason="needs the R4 records")
@pytest.mark.parametrize("scenario", ["need", "depth", "unsolved"])
def test_end_to_end(tmp_path, scenario):
    for L, k in G.CELLS:
        for s in G.SEEDS:
            if scenario == "need":                  # every cell solved; every thought model bypasses
                nr, nb = _fake(G.n_name(L, k, s), L, k, s, 0.0), 1.0
            elif scenario == "depth":               # L2k2 solved and every model uses; other cells nearly solved
                nr, nb = _fake(G.n_name(L, k, s), L, k, s, 1.0 if (L, k) == (2, 2) else 0.0), \
                    1.0 if (L, k) == (2, 2) else 0.995
            else:                                   # L2k2 unsolved; half the thought runs fail to learn
                nr = _fake(G.n_name(L, k, s), L, k, s, 0.0, converged=s % 2 == 0, acc=1.0 if s % 2 == 0 else 0.6)
                nb = 0.98 if (L, k) == (2, 2) else 1.0
            _write(tmp_path, "N", nr)
            _write(tmp_path, "NB", _fake(G.n_name(L, k, s, "baseline"), L, k, s, None, cond="baseline", acc=nb))
    res = A9.analyze(str(tmp_path), R4, R7, R8)
    c = res["checks"]
    assert c["runs"]["N"]["found"] == 80 and c["runs"]["NB"]["found"] == 80
    assert c["single_stage_fixed"] and c["block_and_mix_off"] and c["identity_patch_bitwise"] == "80/80"
    nd = res["need_without_curriculum"]
    assert nd["L2k2"]["class_R4_with_curriculum"] == "solved"                       # real R4: b = 0.9999
    assert nd["L3k3"]["class_R4_with_curriculum"] == "nearly_solved"
    h, hb, s9 = res["H9a"], res["H9b"], res["S9"]
    assert h["R4_same_seeds_use"] == 20                                             # real R4: L2k2 20/20 use
    desc = res["descriptive"]
    if os.path.isdir(os.path.join(R8, "K", "runs")) and os.path.isdir(os.path.join(R7, "I", "runs")):
        assert {"L4k3", "L2k4", "L2k2"} <= set(desc["all_settings_without_curriculum"])
        assert desc["all_settings_without_curriculum"]["L4k3"]["status"] == {"bypass": 12}   # real R7 arm I
    if scenario == "need":
        assert h["class"] == "solved" and h["n_evaluable"] == 20 and h["verdict"] == "supported"
        assert hb["n_evaluable"] == 80 and hb["verdict"] == "supported"
        assert s9["verdict"] == "learned"
        assert desc["N_vs_R4_same_seeds (N|R4)"]["L2k2"] == {"bypass|use": 20}
    elif scenario == "depth":
        assert h["verdict"] == "falsified" and h["use"] == 20
        assert hb["cells_solved"] == ["L2k2"] and hb["verdict"] == "not evaluable"
        assert desc["N_in_cells_not_solved"]["L5k4"] == {"bypass": 20}
    else:
        assert h["class"] == "unsolved" and h["verdict"] == "not evaluable"
        assert h["excluded_not_converged"] == 10
        assert hb["n_cells_with_runs"] == 3 and hb["n_evaluable"] == 30 and hb["verdict"] == "supported"
        assert s9["converged"] == 40 and s9["verdict"] == "partly learned"


def test_grid_jobs(tmp_path):
    js = G.jobs(str(tmp_path))
    assert len(js) == 160 and sum(j[0] == "N" for j in js) == sum(j[0] == "NB" for j in js) == 80
    for arm, name, argv, _ in js:
        assert argv[argv.index("--no_curriculum") + 1] == "fixed"
        assert argv[argv.index("--cond") + 1] == ("baseline" if arm == "NB" else "latent")
        assert "--cell_seeded" in argv and argv[argv.index("--extra_steps") + 1] == "3000" and "--extra_lr_decay" in argv
        assert ("--isr_every" in argv) == (arm == "N")
        assert "--block_start" not in argv and "--mix_routes" not in argv and "--warm_start" not in argv
        assert name.endswith("_nocur")
    assert {int(a[a.index("--seed") + 1]) for _, _, a, _ in js} == set(range(400, 420))
    assert {(int(a[a.index("--L") + 1]), int(a[a.index("--kstar") + 1])) for _, _, a, _ in js} == set(G.CELLS)
