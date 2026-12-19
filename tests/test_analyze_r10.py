"""R10 decision rules on synthetic data, and an end-to-end run of the analysis on fake R10 outputs set against
the real R4, R5 (arm D), R7 (arms I and JD2), R8 (arm M) and R9 (arm N) records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import analyze_r10 as A  # noqa: E402
import grid_r10 as G  # noqa: E402
from analyze_r5 import isr_any  # noqa: E402

ROOT = os.path.join(HERE, "..")
R = {r: os.path.join(ROOT, f"results_{r}") for r in ("r4", "r5", "r7", "r8", "r9")}


def test_decide_H10a():
    assert A.decide_H10a(20, 29, 1e-6) == "not evaluable"
    assert A.decide_H10a(11, 36, 0.001) == "creates use"        # 0.306
    assert A.decide_H10a(10, 36, 0.001) == "partial"            # 0.278
    assert A.decide_H10a(20, 36, 0.06) == "partial"             # large share, not significant against I
    assert A.decide_H10a(4, 36, 0.06) == "partial"              # 0.111
    assert A.decide_H10a(3, 36, 0.125) == "does not create use"  # 0.083
    assert A.decide_H10a(0, 36, 1.0) == "does not create use"


def test_decide_H10c():
    assert A.decide_H10c(50, 59, 1e-9) == "not evaluable"
    assert A.decide_H10c(24, 80, 1e-4) == "creates use"         # exactly 0.30
    assert A.decide_H10c(23, 80, 1e-4) == "partial"
    assert A.decide_H10c(40, 80, 0.2) == "partial"
    assert A.decide_H10c(7, 80, 0.9) == "does not create use"   # 0.0875
    assert A.decide_H10c(8, 80, 0.9) == "partial"               # exactly 0.10


def test_decide_H10b():
    assert A.decide_H10b(36, 0, 29, 1e-9) == "not evaluable"    # too few seeds
    assert A.decide_H10b(10, 0, 36, 1e-3) == "not evaluable"    # C 0.278: nothing to block
    assert A.decide_H10b(11, 0, 36, 1e-3) == "route persists"
    assert A.decide_H10b(30, 3, 36, 1e-6) == "route persists"   # CD 0.083
    assert A.decide_H10b(30, 4, 36, 1e-6) == "partial"          # CD 0.111
    assert A.decide_H10b(30, 11, 36, 0.06) == "route does not persist"
    assert A.decide_H10b(30, 11, 36, 1e-4) == "partial"         # CD 0.306 but clearly fewer than C
    assert A.decide_H10b(20, 30, 36, 0.99) == "route does not persist"


def test_decide_S10():
    assert A.decide_S10(99, 99) == "not evaluable"
    assert A.decide_S10(122, 152) == "learned"                  # 0.803
    assert A.decide_S10(121, 152) == "partly learned"
    assert A.decide_S10(76, 152) == "partly learned"            # exactly 0.50
    assert A.decide_S10(75, 152) == "not learned"


def test_stage_helpers():
    log = [{"coconut_stage": 0, "acc_stage_format": 1.0},
           {"coconut_stage": 1, "acc_stage_format": 0.99, "isr": {"1": {"isr": 0.2}}},
           {"coconut_stage": 2, "acc_stage_format": 0.90, "isr": {"1": {"isr": 0.9}, "2": {"isr": 0.1}}},
           {"coconut_stage": 3, "acc_stage_format": 0.97, "isr": {"1": {"isr": 0.1}, "2": {"isr": 0.8}, "3": {"isr": 0.0}}}]
    assert [A.stage_status(e) for e in log] == ["no_thoughts", "bypass", "not_converged", "use"]
    assert A.first_use_stage(log) == 3
    assert A.first_use_stage(log[:3]) is None
    assert A.snap_st({"snapshot": {"isr_max": 0.5, "converged": True}}) == "middle"
    assert A.snap_st({}) == "missing"


def _fake_id(name, L, k, s, isr1, warm):
    """An ID run: R7 arm I's protocol (one stage, no Coconut stages) from a warm start."""
    return {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": "latent", "block_start": False,
                                     "mix_routes": False, "no_curriculum": "fixed", "coconut": False, "warm_start": warm},
            "converged": True, "acc_at_kstar": 1.0, "reached_final_stage": True, "wallclock_s": 50.0,
            "curriculum_log": [{"stage_kmax": k, "steps": 250, "mastered": True}],
            "isr": {str(j): (isr1 if j == 1 else 0.0) for j in range(1, k + 1)},
            "identity_patch": {"bitwise_equal": True},
            "isr_cross": {str(j): {"m_hat": 1 if isr1 > 0.7 else None} for j in range(1, k + 1)},
            "attn_to_x_maxhead": {"1": {"EOT": 0.1 if isr1 > 0.7 else 0.9}},
            "main_isr_log": [{"step": 250, "acc": 1.0, "isr": {"1": isr1}}],
            "snapshot": {"isr_max": isr1, "converged": True}, "warm_start_acc": {"T0": 1.0, "Tk": 0.2}}


def _fake(name, L, k, s, isr1, converged=True, warm="", acc=None):
    stages = [{"coconut_stage": t, "stage_kmax": t, "steps": 250 * (t + 1), "stage_steps": 250, "mastered": True,
               "acc_stage_format": 1.0, "acc_all_thoughts": 1.0} for t in range(k + 1)]
    for t in range(1, k + 1):
        stages[t]["isr"] = {str(j): {"isr": isr1 if (j == 1 and t == k) else 0.0} for j in range(1, t + 1)}
    r = {"name": name, "config": {"L": L, "kstar": k, "seed": s, "cond": "latent", "block_start": False,
                                  "mix_routes": False, "no_curriculum": "", "coconut": True, "warm_start": warm},
         "converged": converged, "acc_at_kstar": acc if acc is not None else (1.0 if converged else 0.6),
         "reached_final_stage": True, "curriculum_log": stages, "wallclock_s": 100.0,
         "isr": {str(j): (isr1 if j == 1 else 0.0) for j in range(1, k + 1)},
         "identity_patch": {"bitwise_equal": True},
         "isr_cross": {str(j): {"m_hat": 1 if isr1 > 0.7 else None} for j in range(1, k + 1)},
         "attn_to_x_maxhead": {"1": {"EOT": 0.1 if isr1 > 0.7 else 0.9}},
         "snapshot": {"isr_max": isr1, "converged": converged}}
    if warm:
        r["warm_start_acc"] = {"T0": 1.0, "Tk": 0.1}
    return r


def _write(root, sub, r):
    d = os.path.join(root, sub, "runs")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["name"] + ".json"), "w"))


def _r4(L, k, s):
    r = json.load(open(os.path.join(R["r4"], "runs", f"L{L}_k{k}_latent_s{s}.json")))
    return isr_any(r["isr"]), r["converged"]


@pytest.mark.skipif(not all(os.path.isdir(p) for p in R.values()), reason="needs the R4, R5, R7, R8 and R9 records")
@pytest.mark.parametrize("scenario", ["as_r4", "none"])
def test_end_to_end(tmp_path, scenario):
    """as_r4: every Coconut run copies the R4 status of its seed (C and C9), and CD bypasses.
    none: every run bypasses; a quarter of CD fails to converge."""
    for L, k in G.CELLS:
        for s in G.SEEDS:
            a4, c4 = _r4(L, k, s)
            _write(tmp_path, "C", _fake(G.c_name(L, k, s, "C"), L, k, s, a4 if scenario == "as_r4" else 0.0, c4))
            _write(tmp_path, "CD", _fake(G.c_name(L, k, s, "CD"), L, k, s, 0.0,
                                         converged=scenario == "as_r4" or s % 4 != 0, warm=G.warm_model(L, k, s, R["r4"])))
            _write(tmp_path, "ID", _fake_id(G.c_name(L, k, s, "ID"), L, k, s, 0.0, G.warm_model(L, k, s, R["r4"])))
    for L, k in G.C9_CELLS:
        for s in G.C9_SEEDS:
            a4, c4 = _r4(L, k, s)
            _write(tmp_path, "C9", _fake(G.c_name(L, k, s, "C9"), L, k, s, a4 if scenario == "as_r4" else 0.0, c4))
    res = A.analyze(str(tmp_path), R["r4"], R["r5"], R["r7"], R["r8"], R["r9"])
    c = res["checks"]
    assert c["runs"]["C"]["found"] == c["runs"]["CD"]["found"] == c["runs"]["ID"]["found"] == 36
    assert c["runs"]["C9"]["found"] == 80
    assert c["coconut_flags"] and c["stages_in_order"] and c["warm_start_only_CD_ID"] and c["ID_single_stage_fixed"]
    assert c["identity_patch_bitwise"] == "188/188" and c["reached_final_stage"] == "152/152"
    h, hb, hc, s10 = res["H10a"], res["H10b"], res["H10c"], res["S10"]
    assert h["I_use"] == 0 and h["n_evaluable"] == 36                                   # real R7 arm I: 0/36
    assert hc["N_use"] == 9 and hc["n_evaluable"] == 80                                 # real R9 arm N: 9/80
    d = res["descriptive"]
    assert d["C_vs_R8_M_hop_mixture"]["M_use"] == 5                                     # real R8 arm M: 5/36
    assert d["C_vs_R5_D_warm_hop_curriculum"]["D_use"] == 2                            # real R5 arm D: 2/36
    if scenario == "as_r4":
        assert h["C_use"] == 20 and h["verdict"] == "creates use"                       # R4: 20/36
        assert hb["CD_use"] == 0 and hb["verdict"] == "route persists"
        assert hc["C9_use"] == 77 - 20 and hc["verdict"] == "creates use"               # R4 in R9's cells: 57/80
        assert d["C_vs_R4_hop_curriculum"]["C_only"] == d["C_vs_R4_hop_curriculum"]["R4_only"] == 0
        assert d["pooled_C_C9_vs_no_curriculum"]["Co_use"] == 77 and d["pooled_C_C9_vs_no_curriculum"]["none_use"] == 9
        assert s10["verdict"] == "learned"
        assert d["CD"]["warm_start_acc_median"] == {"T0": 1.0, "Tk": 0.1}
        assert d["two_by_two"]["users"] == {"coconut_random": 20, "coconut_solving_start": 0, "none_random (R7 I)": 0,
                                            "none_solving_start": 0} and d["two_by_two"]["n_all_four_converged"] == 36
        assert d["ID"]["final_status"] == {"bypass": 36} and d["ID"]["warm_start_acc_median"]["Tk"] == 0.2
        assert d["ID"]["first_converged_status_to_final"] == {"bypass->bypass": 36}
        assert d["C"]["users_by_stage_end"]["1"] == "0/36"                              # fakes use only at stage k*
        assert set(d["C"]["first_use_stage_to_final"]) <= {"None->bypass", "None->middle", "None->not_converged",
                                                           "3->use", "4->use", "3->not_converged", "4->not_converged"}
    else:
        assert h["verdict"] == hc["verdict"] == "does not create use"
        assert hb["verdict"] == "not evaluable" and hb["excluded_CD_not_converged_or_missing"] == 9
        assert s10["converged"] == 152 - 9 and s10["n"] == 152 and s10["verdict"] == "learned"   # ID not counted
        assert d["C"]["final_status"] == {"bypass": 36}


def test_grid_jobs(tmp_path):
    js = G.jobs(str(tmp_path), r4=R["r4"])
    assert len(js) == 188 and [sum(j[0] == a for j in js) for a in ("C", "CD", "C9", "ID")] == [36, 36, 80, 36]
    assert len({j[1] for j in js if j[0] != "C9"}) == 108                               # C, CD and ID names differ
    for arm, name, argv, _ in js:
        assert "--cell_seeded" in argv and argv[argv.index("--cond") + 1] == "latent"
        assert argv[argv.index("--extra_steps") + 1] == "3000" and "--extra_lr_decay" in argv
        assert "--mix_routes" not in argv and "--block_start" not in argv
        if arm == "ID":                                                                 # R7 arm I's protocol
            assert "--coconut" not in argv and argv[argv.index("--no_curriculum") + 1] == "fixed"
            assert "--max_steps" not in argv and argv[argv.index("--isr_every") + 1] == "250"
        else:
            assert "--coconut" in argv and "--no_curriculum" not in argv and "--isr_every" not in argv
            assert argv[argv.index("--max_steps") + 1] == "25000" and argv[argv.index("--max_stage_steps") + 1] == "5000"
        assert ("--warm_start" in argv) == (arm in ("CD", "ID"))
        if arm in ("CD", "ID"):
            w = argv[argv.index("--warm_start") + 1]
            assert os.path.basename(w) == f"L{argv[1]}_k{argv[3]}_baseline_s{argv[5]}.pt"
            if os.path.isdir(os.path.join(R["r4"], "models")):
                assert os.path.exists(w)
