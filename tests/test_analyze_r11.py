"""Decision rules of round 11 (src/analyze_r11.py) on synthetic records."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import analyze_r11 as A  # noqa: E402
import grid_r11 as G  # noqa: E402
from r11_coconut import ARMS, SEEDS  # noqa: E402


def rec(arm, seed, isr=0.0, acc=0.97, choice=0.97, pairs=900, valid40=None, valid50=None, ident=True):
    r = {"arm": arm, "seed": seed, "schedule": ARMS[arm]["schedule"], "acc_gen": acc, "acc_choice": choice,
         "acc_choice_partners": choice,
         "train": {"valid": [{"epoch": 40, "acc_gen": valid40 if valid40 is not None else acc},
                             {"epoch": 50, "acc_gen": valid50 if valid50 is not None else acc}],
                   "resumed_at_epoch": [], "events": []}}
    if r["schedule"] != "nothought":
        pt = {str(j): {"isr": isr if j == 6 else 0.0, "isr_all": isr,
                       "gen_both_correct": {"donor": 0, "base": 0, "other": 0}} for j in range(1, 7)}
        r.update({"swap": {"isr_any": isr, "j_star": 6, "n_both_correct": pairs, "per_thought": pt},
                  "ablations": {**{str(j): 0.9 for j in range(1, 7)}, "all": 0.5},
                  "readout": {str(j): {k: 0.1 for k in ("frontier", "even_frontier", "reached", "even_reached",
                                                        "path", "even_path")} for j in range(1, 7)},
                  "identity_patch_ok": ident})
    return r


def write(root, arm, isrs=None, accs=None, **kw):
    os.makedirs(os.path.join(root, arm), exist_ok=True)
    for i, s in enumerate(SEEDS):
        isr = isrs[i] if isrs is not None else 0.0
        acc = accs[i] if accs is not None else kw.get("acc", 0.97)
        k = {key: v for key, v in kw.items() if key != "acc"}
        with open(os.path.join(root, arm, f"{arm}_s{s}.json"), "w") as f:
            json.dump(rec(arm, s, isr=isr, acc=acc, **k), f)


U, B, M = 0.95, 0.02, 0.5


def scenario(root, pc, pn, pd, sc, pb_acc=0.77, sb_acc=0.6, pc_acc=0.97):
    write(root, "PC", pc, acc=pc_acc)
    write(root, "PN", pn, acc=0.78)
    write(root, "PD", pd)
    write(root, "SC", sc, acc=0.9)
    write(root, "SN", [B] * 10, acc=0.7)
    write(root, "PB", acc=pb_acc)
    write(root, "SB", acc=sb_acc)


def test_stats():
    assert A.mcnemar_one_sided(5, 0) == pytest.approx(1 / 32)
    assert A.mcnemar_one_sided(0, 0) == 1.0
    assert A.mcnemar_two_sided(5, 0) == pytest.approx(1 / 16)
    lo, hi = A.wilson(9, 36)
    assert lo == pytest.approx(0.1375, abs=1e-3) and hi == pytest.approx(0.4107, abs=1e-3)


def test_status_and_trained():
    assert A.status(rec("PC", 1100, isr=0.71)) == "use"
    assert A.status(rec("PC", 1100, isr=0.7)) == "middle"
    assert A.status(rec("PC", 1100, isr=0.29)) == "bypass"
    assert not A.trained(rec("PC", 1100, choice=0.59))
    assert not A.trained(rec("PC", 1100, pairs=99))
    assert A.trained(rec("PB", 1100, choice=0.6))
    assert not A.trained(None)


def test_creates_use_and_need_present(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 9 + [B], [U] * 3 + [B] * 7)
    r = A.analyze(str(tmp_path))
    assert r["S11"]["outcome"] == "replicated" and r["S11"]["wave2_allowed"]
    assert r["N11_P"]["outcome"] == "no-thought falls short"
    assert r["H11a"]["outcome"] == "creates use" and r["H11a"]["account_prediction"] == "no difference"
    assert r["H11b"]["outcome"] == "route does not persist"
    assert r["H11b"]["account_prediction"] == "route does not persist"
    assert r["H11c"]["outcome"] == "pretraining increases use"
    assert r["sanity_identity_patch"]


def test_no_difference_route_persists(tmp_path):
    scenario(str(tmp_path), [U] * 8 + [B] * 2, [U] * 8 + [M, B], [B] * 10, [U] * 8 + [B] * 2, pb_acc=0.96)
    r = A.analyze(str(tmp_path))
    assert r["N11_P"]["outcome"] == "no-thought solves"
    assert r["H11a"]["outcome"] == "no difference" and r["H11a"]["account_prediction"] == "creates use"
    assert r["H11b"]["outcome"] == "route persists"
    assert r["H11c"]["outcome"] == "no detectable difference"


def test_reduces_partial_not_evaluable(tmp_path):
    scenario(str(tmp_path), [B] * 10, [U] * 7 + [B] * 3, [B] * 10, [U] * 10, pb_acc=0.92)
    r = A.analyze(str(tmp_path))
    assert r["H11a"]["outcome"] == "reduces use"
    assert r["H11b"]["outcome"] == "not evaluable"  # fewer than 5 PC users
    assert r["H11c"]["outcome"] == "pretraining reduces use"
    assert r["N11_P"]["outcome"] == "unclear" and r["H11a"]["account_prediction"] is None
    scenario(str(tmp_path), [U] * 4 + [B] * 6, [U] * 1 + [B] * 9, [U] * 2 + [B] * 8, [U] * 4 + [B] * 6)
    r = A.analyze(str(tmp_path))
    assert r["H11a"]["outcome"] == "partial"  # 4 vs 1: neither rule
    assert r["H11b"]["outcome"] == "not evaluable"


def test_h11b_partial(tmp_path):
    scenario(str(tmp_path), [U] * 8 + [B] * 2, [B] * 10, [U] * 4 + [B] * 6, [U] * 8 + [B] * 2)
    r = A.analyze(str(tmp_path))
    assert r["H11b"]["outcome"] == "partial"


def test_untrained_runs_drop_out(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 10, [U] * 10)
    write(str(tmp_path), "SC", [U] * 10, acc=0.5, choice=0.55)
    r = A.analyze(str(tmp_path))
    assert r["H11c"]["n"] == 0 and r["H11c"]["outcome"] == "not evaluable"
    assert r["descriptive"]["arms"]["SC"]["n_trained"] == 0


def test_s11_gate(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 10, [U] * 10, pc_acc=0.85)
    r = A.analyze(str(tmp_path))
    assert r["S11"]["outcome"] == "not replicated" and not r["S11"]["wave2_allowed"]
    write(str(tmp_path), "PC", [U] * 10, accs=[0.95] * 6 + [0.8] * 4)
    assert A.s11(A.load(str(tmp_path)))["outcome"] == "partial"
    os.remove(os.path.join(str(tmp_path), "PC", "PC_s1100.json"))
    assert A.s11(A.load(str(tmp_path)))["outcome"] == "incomplete"


def test_need_provisional_and_not_evaluable(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 10, [U] * 10)
    write(str(tmp_path), "PB", acc=0.77, valid40=0.70, valid50=0.75)
    r = A.analyze(str(tmp_path))
    assert r["N11_P"]["provisional_still_improving"]
    os.remove(os.path.join(str(tmp_path), "SB", "SB_s1100.json"))
    os.remove(os.path.join(str(tmp_path), "SB", "SB_s1101.json"))
    os.remove(os.path.join(str(tmp_path), "SB", "SB_s1102.json"))
    assert A.analyze(str(tmp_path))["N11_S"]["outcome"] == "not evaluable"


def test_identity_failure_flagged(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 10, [U] * 10)
    write(str(tmp_path), "PN", [B] * 10, ident=False)
    assert not A.analyze(str(tmp_path))["sanity_identity_patch"]


def test_grid_jobs_and_wave2_gate(tmp_path):
    assert len(G.jobs(1)) == 30 and len(G.jobs(2)) == 40
    assert {a for a, _ in G.jobs(1)} == {"PB", "SB", "PC"} and {a for a, _ in G.jobs(2)} == {"PD", "PN", "SC", "SN"}
    assert set(G.jobs(1) + G.jobs(2)) == {(a, s) for a in ARMS for s in SEEDS}
    cmd = " ".join(G.command("PD"))
    assert "--array=0-9" in cmd and "--gres=gpu:a100-40gb:1" in cmd and cmd.endswith("slurm/r11_run.sbatch PD")
    missing, gate = G.wave2_ready(str(tmp_path))
    assert len(missing) == 30 and gate["outcome"] == "incomplete"


def test_h11c_five_to_none_is_not_significant_two_sided(tmp_path):
    scenario(str(tmp_path), [U] * 10, [B] * 10, [U] * 10, [U] * 5 + [B] * 5)
    assert A.analyze(str(tmp_path))["H11c"]["outcome"] == "no detectable difference"  # p = 1/16
