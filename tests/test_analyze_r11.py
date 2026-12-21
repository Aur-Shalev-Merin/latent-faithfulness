"""Decision rules of round 11 (src/analyze_r11.py) and the launcher's gates, on synthetic records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import analyze_r11 as A  # noqa: E402
import grid_r11 as G  # noqa: E402
from r11_coconut import ARMS, KEYS, SEEDS  # noqa: E402

U, B, M = 0.95, 0.02, 0.5


def rec(arm, seed, isr=0.0, acc=0.97, choice=0.97, pairs=900, acc50=None, erase=0.97, ident=True,
        abl=0.96):
    r = {"arm": arm, "seed": seed, "schedule": ARMS[arm]["schedule"], "acc_gen": acc, "acc_choice": choice,
         "acc_choice_partners": choice,
         "train": {"valid": [], "resumed_at_epoch": [], "events": [],
                   "at_coconut_end": {"epoch": 50, "acc_gen": acc if acc50 is None else acc50,
                                      "acc_choice": choice}}}
    if r["schedule"] != "nothought":
        ea = {f"{s}_{f}": erase for s in ("gen", "choice") for f in ("question_only", "markers_only")}
        r["train"]["at_coconut_end"]["erase_all"] = ea
        pt = {str(j): {"isr": isr if j == 6 else 0.0, "isr_all": isr,
                       "gen_both_correct": {"donor": 0, "base": 0, "other": 0}} for j in range(1, 7)}
        r.update({"swap": {"isr_any": isr, "j_star": 6, "n_both_correct": pairs, "per_thought": pt},
                  "ablations": {**{str(j): abl for j in range(1, 7)}, "all": 0.5},
                  "erase_all": ea,
                  "readout": {str(j): {k: 0.1 for k in KEYS} for j in range(1, 7)},
                  "identity_patch_ok": ident})
    return r


def write(root, arm, isrs=None, accs=None, seeds=SEEDS, sub="", **kw):
    os.makedirs(os.path.join(root, sub, arm), exist_ok=True)
    for i, s in enumerate(seeds):
        k = dict(kw)
        if isrs is not None:
            k["isr"] = isrs[i]
        if accs is not None:
            k["acc"] = accs[i]
        with open(os.path.join(root, sub, arm, f"{arm}_s{s}.json"), "w") as f:
            json.dump(rec(arm, s, **k), f)


def scenario(root, pc, pn, pw, sc=None, sn=None, pb_acc=1.0, sb_acc=0.6, pc_acc=0.97):
    write(root, "PC", pc, acc=pc_acc)
    write(root, "PN", pn, acc=0.97)
    write(root, "PW", pw)
    write(root, "PB", acc=pb_acc)
    if sc is not None:
        write(root, "SC", sc, acc=0.95)
        write(root, "SN", sn if sn is not None else [U] * 10, acc=0.7)
        write(root, "SB", acc=sb_acc)


def test_stats():
    assert A.mcnemar_one_sided(5, 0) == pytest.approx(1 / 32)
    assert A.mcnemar_one_sided(0, 0) == 1.0
    assert A.mcnemar_two_sided(5, 0) == pytest.approx(1 / 16)
    lo, hi = A.wilson(9, 36)
    assert lo == pytest.approx(0.1375, abs=1e-3) and hi == pytest.approx(0.4107, abs=1e-3)


def test_status_trained_converged():
    assert A.status(rec("PC", 1100, isr=0.71)) == "use"
    assert A.status(rec("PC", 1100, isr=0.7)) == "middle"
    assert A.status(rec("PC", 1100, isr=0.29)) == "bypass"
    assert A.detailed_status(rec("PC", 1100, isr=0.5, choice=0.97, abl=0.87)) == "middle, erase-sensitive"
    assert A.detailed_status(rec("PC", 1100, isr=0.5, choice=0.97, abl=0.8701)) == "middle, unclear"
    assert not A.trained(rec("PC", 1100, choice=0.59))
    assert not A.trained(rec("PC", 1100, pairs=99))
    assert A.trained(rec("PB", 1100, choice=0.6)) and not A.trained(None)
    assert A.converged(rec("SC", 1100, acc=0.9)) and not A.converged(rec("SC", 1100, acc=0.899))


def test_predicted_world_solved(tmp_path):
    """PB solves; PC, PN and PW bypass; SC converges and uses."""
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, sc=[U] * 10, sn=[U] * 10, sb_acc=0.6)
    r = A.analyze(str(tmp_path))
    assert r["S11"]["outcome"] == "replicated" and r["E11"]["outcome"] == "replicated"
    assert r["N11_P"]["outcome"] == "solved" and r["N11_S"]["outcome"] == "unsolved"
    assert r["H11a"]["outcome"] == "supported"
    assert r["H11b_PN"]["outcome"] == "supported" and r["H11b_PN"]["prediction"] == "bypass"
    assert r["H11b_SN"]["outcome"] == "supported" and r["H11b_SN"]["prediction"] == "use"
    assert r["H11c"]["outcome"] == "no difference" and r["H11c"]["prediction"] == "no difference"
    assert r["H11d"]["outcome"] == "supported" and r["H11d"]["ceiling"]
    assert r["H11e"]["outcome"] == "pretraining reduces use"
    assert r["sanity_identity_patch"]


def test_unsolved_need_and_falsifications(tmp_path):
    scenario(str(tmp_path), [U] * 6 + [B] * 4, [U] * 10, [B] * 10, pb_acc=0.95)
    r = A.analyze(str(tmp_path))
    assert r["N11_P"]["outcome"] == "unsolved"
    assert r["H11a"]["outcome"] == "falsified"
    assert r["H11b_PN"]["outcome"] == "supported"
    assert r["H11c"]["outcome"] == "partial" and r["H11c"]["prediction"] == "reduces use"
    assert r["H11d"]["outcome"] == "supported" and not r["H11d"]["ceiling"]
    assert r["H11e"]["outcome"] == "not run (SC pilot did not converge)"
    assert r["H11b_SN"]["outcome"] == "not evaluable" and r["N11_S"]["outcome"] == "not evaluable"


def test_h11a_partial_h11b_partial_and_falsified(tmp_path):
    scenario(str(tmp_path), [U] * 3 + [B] * 7, [U] * 2 + [B] * 8, [B] * 10)
    r = A.analyze(str(tmp_path))
    assert r["H11a"]["outcome"] == "partial"           # 3 users: neither <= 2 nor > 3
    assert r["H11b_PN"]["outcome"] == "partial"        # solved: 8 bypass (< 9), 2 users (not > 2)
    scenario(str(tmp_path), [B] * 10, [U] * 3 + [B] * 7, [B] * 10)
    assert A.analyze(str(tmp_path))["H11b_PN"]["outcome"] == "falsified"
    scenario(str(tmp_path), [B] * 10, [U] * 8 + [B] * 2, [B] * 10, pb_acc=0.9)
    r = A.analyze(str(tmp_path))
    assert r["H11b_PN"]["outcome"] == "partial"        # unsolved: 8 users, between 7 and 9
    assert r["H11c"]["outcome"] == "reduces use"
    scenario(str(tmp_path), [B] * 10, [U] * 6 + [B] * 4, [B] * 10, pb_acc=0.9)
    assert A.analyze(str(tmp_path))["H11b_PN"]["outcome"] == "falsified"


def test_nearly_solved_has_no_prediction(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, pb_acc=0.995)
    r = A.analyze(str(tmp_path))
    assert r["N11_P"]["outcome"] == "nearly solved"
    assert r["H11b_PN"]["outcome"] == "no prediction (nearly solved)" and r["H11c"]["prediction"] is None


def test_need_threshold_is_one_error_in_800(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, pb_acc=799 / 800)
    assert A.analyze(str(tmp_path))["N11_P"]["outcome"] == "solved"
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, pb_acc=798 / 800)
    assert A.analyze(str(tmp_path))["N11_P"]["outcome"] == "nearly solved"


def test_h11d_falsified_and_partial(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [U] * 5 + [B] * 5)
    assert A.analyze(str(tmp_path))["H11d"]["outcome"] == "falsified"   # 5 against 0, p = 1/32
    scenario(str(tmp_path), [B] * 10, [B] * 10, [U] * 3 + [M] + [B] * 6)
    r = A.analyze(str(tmp_path))
    assert r["H11d"]["outcome"] == "partial"                             # 4 against 0, p = 1/16


def test_h11e_needs_converged_sc(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, sc=[U] * 10)
    write(str(tmp_path), "SC", [U] * 10, accs=[0.95] * 7 + [0.7] * 3)
    r = A.analyze(str(tmp_path))
    assert r["H11e"]["n_SC_converged"] == 7 and r["H11e"]["outcome"] == "not evaluable"
    write(str(tmp_path), "SC", [U] * 5 + [B] * 5, acc=0.95)
    assert A.analyze(str(tmp_path))["H11e"]["outcome"] == "no detectable difference"  # 5 vs 0 two-sided


def test_s11_and_e11(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10, pc_acc=0.85)
    r = A.analyze(str(tmp_path))
    assert r["S11"]["outcome"] == "not replicated" and not r["S11"]["wave2_allowed"]
    write(str(tmp_path), "PC", [B] * 10, acc50=0.95, choice=0.97, erase=0.95)   # drop 0.02
    r = A.analyze(str(tmp_path))
    assert r["S11"]["outcome"] == "replicated" and r["E11"]["outcome"] == "replicated"
    write(str(tmp_path), "PC", [B] * 10, acc50=0.95, choice=0.97, erase=0.90)   # drop 0.07
    assert A.analyze(str(tmp_path))["E11"]["outcome"] == "partial"
    write(str(tmp_path), "PC", [B] * 10, acc50=0.95, choice=0.97, erase=0.87)   # drop 0.10
    assert A.analyze(str(tmp_path))["E11"]["outcome"] == "not replicated"
    write(str(tmp_path), "PC", [B] * 10, accs=[0.95] * 6 + [0.8] * 4)
    assert A.s11(A.load(str(tmp_path)))["outcome"] == "partial"
    os.remove(os.path.join(str(tmp_path), "PC", "PC_s1100.json"))
    assert A.s11(A.load(str(tmp_path)))["outcome"] == "incomplete"


def test_identity_failure_flagged(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10)
    write(str(tmp_path), "PN", [B] * 10, ident=False)
    assert not A.analyze(str(tmp_path))["sanity_identity_patch"]


def write_dry(root, pc=0.97, sc=(0.6, 0.62), ident=True):
    write(root, "PC", seeds=[992], sub="dry", acc=pc, ident=ident)
    write(root, "PB", seeds=[992], sub="dry", acc=0.99)
    write(root, "SC", seeds=[993, 994], accs=list(sc), sub="dry")


def test_dry_gate(tmp_path):
    root = str(tmp_path)
    assert not A.dry_gate(root)["grid_allowed"]
    write_dry(root)
    g = A.dry_gate(root)
    assert g["grid_allowed"] and not g["s_arms"]
    write_dry(root, sc=(0.6, 0.91))
    assert A.dry_gate(root)["s_arms"]
    write_dry(root, pc=0.85)
    assert not A.dry_gate(root)["grid_allowed"]
    write_dry(root, ident=False)
    assert not A.dry_gate(root)["grid_allowed"]


def test_grid_waves_and_gates(tmp_path):
    root = str(tmp_path)
    assert {a for a, _ in G.jobs(1, False)} == {"PB", "PC"} and {a for a, _ in G.jobs(2, False)} == {"PW", "PN"}
    assert set(G.jobs(1) + G.jobs(2)) == {(a, s) for a in ARMS for s in SEEDS}
    dry = G.commands("dry", root)
    assert len(dry) == 4 and all(c[-1] == "--dry" for c in dry)
    assert [c[-3:-1] for c in dry] == [["PC", "992"], ["PB", "992"], ["SC", "993"], ["SC", "994"]]
    with pytest.raises(AssertionError):
        G.commands("1", root)                      # no dry runs yet
    write_dry(root)
    w1 = G.commands("1", root)
    assert [c[-1] for c in w1] == ["PB", "PC"] and "--array=0-9" in w1[0]
    with pytest.raises(AssertionError):
        G.commands("2", root)                      # wave 1 not finished
    write(root, "PB", acc=1.0)
    write(root, "PC", [B] * 10)
    assert [c[-1] for c in G.commands("2", root)] == ["PW", "PN"]
    write(root, "PC", [B] * 10, acc50=0.8)
    with pytest.raises(AssertionError):
        G.commands("2", root)                      # S11 not replicated
    write_dry(root, sc=(0.95, 0.5))
    assert [c[-1] for c in G.commands("1", root)] == ["PB", "PC", "SB"]


def test_need_mean_of_mixed_runs_at_threshold(tmp_path):
    scenario(str(tmp_path), [B] * 10, [B] * 10, [B] * 10)
    write(str(tmp_path), "PB", accs=[1.0] * 5 + [798 / 800] * 5)  # mean exactly 799/800
    assert A.analyze(str(tmp_path))["N11_P"]["outcome"] == "solved"
