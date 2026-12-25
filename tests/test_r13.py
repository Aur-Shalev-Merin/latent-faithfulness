"""Round 13 (src/r13.py, src/analyze_r13.py) on CPU, with test_r11's tiny model and synthetic ProsQA rows."""
import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
pytest.importorskip("transformers")
import analyze_r13 as A  # noqa: E402
import r11_coconut as R  # noqa: E402
import r13 as Z  # noqa: E402
from test_r11 import rows, tiny_config, tiny_model, tok  # noqa: E402,F401


def test_layout(rows, tok):  # noqa: F811
    f, g = Z.NoThoughts(tok), R.Fmt(tok)
    for f.skip in range(7):
        p, s = f.example(rows[0], 0, True)
        assert (p, s) == g.example(rows[0], f.skip, True)      # PC's text at this stage, thoughts left out
        assert p[-1] == g.start and s[0] == g.end
    with pytest.raises(AssertionError):
        f.example(rows[0], 1, True)


def tiny(tmp, rows, tok, log=lambda m: None):  # noqa: F811
    return Z.train(1100, str(tmp), (rows[:16], rows[16:20], rows[20:24]), tok, config=tiny_config(tok), micro=2,
                   precision="fp32", device="cpu", epochs=7, coconut_epochs=6, batch=8, shard=4, steps_per_epoch=2, chunk=4, log=log)


def test_same_as_pc_until_a_step_is_removed_and_resumable(rows, tok, tmp_path):  # noqa: F811
    """Stage 0 (epochs 0-4) is the same computation as round 11's arm PC; from stage 1 on it is not."""
    z = tiny(tmp_path / "z", rows, tok)
    pc = R.train("PC", 1100, str(tmp_path / "pc"), (rows[:16], rows[16:20], rows[20:24]), tok, config=tiny_config(tok), micro=2,
                 precision="fp32", device="cpu", epochs=7, coconut_epochs=6, batch=8, shard=4, steps_per_epoch=2, chunk=4)
    assert z["train"]["losses"][:10] == pc["train"]["losses"][:10]
    assert z["train"]["losses"][10:] != pc["train"]["losses"][10:]
    assert [v["skip"] for v in z["train"]["valid"]] == [0, 1] and z["train"]["at_coconut_end"]["epoch"] == 6

    def stop(m):
        if "epoch 6/" in m:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        tiny(tmp_path / "r", rows, tok, stop)
    r = tiny(tmp_path / "r", rows, tok)
    assert r["train"]["losses"] == z["train"]["losses"] and r["margin"] == z["margin"] and r["train"]["resumed_at_epoch"] == [6]


def test_measure_uses_the_final_format(rows, tok):  # noqa: F811
    m, f = tiny_model(tok), Z.NoThoughts(tok)
    r = Z.measure(m, f, rows[:6], 3, chunk=4)
    assert f.skip == 6 and len(r["margin"]) == 12 and r["strata"] is None
    assert r["acc_choice"] == sum(R.accuracy_choice(m, R.Fmt(tok), rows[:6], 0, True)) / 6


def test_paired_statistics():
    r = A.paired([0.98] * 10, [0.97, 0.98] * 5)
    assert r["mean_diff"] == pytest.approx(0.005) and r["ci"][1] == pytest.approx(0.005 + 2.2622 * 0.0052705 / 10 ** 0.5, abs=1e-5)
    assert A.paired([1.0] * 10, [0.5] * 10)["p_positive"] == 1 / 1024
    assert not A.paired([1.0] * 7, [0.5] * 7)["evaluable"]


def world(tmp, z, conflict=0.76, n=10):
    for a, v in (("PC", 0.98), ("PB", 0.78)):
        os.makedirs(tmp / "r11" / a, exist_ok=True)
        for s in A.SEEDS:
            (tmp / "r11" / a / f"{a}_s{s}.json").write_text(json.dumps({"acc_gen": v + (s % 2) * 0.004, "acc_choice_partners": 0.5,
                                                                       "train": {"at_coconut_end": {"acc_gen": v}}}))
    g = {k: {"full": {A.CONFLICT: 0.76}} for k in ("acc", "same_option", "both_right")}
    (tmp / "r11" / "posthoc_r11.json").write_text(json.dumps({"runs": {"PC": {str(s): g for s in A.SEEDS}}}))
    d = tmp / "r13" / "PZ"
    os.makedirs(d, exist_ok=True)
    for f in d.glob("*"):
        f.unlink()
    for s in A.SEEDS[:n]:
        (d / f"PZ_s{s}.json").write_text(json.dumps({"acc_gen": z + (s % 3) * 0.002, "acc_choice_partners": 0.5,
            "strata": {"acc": {A.CONFLICT: conflict + (s % 2) * 0.01}},
            "train": {"at_coconut_end": {"acc_gen": z}, "valid": [], "resumed_at_epoch": [], "events": []}}))
    r = A.analyze(str(tmp / "r13"), str(tmp / "r11"))
    return [r[h]["outcome"] for h in ("H13a", "H13b", "H13c")]


def test_outcomes(tmp_path):
    assert world(tmp_path, 0.975) == ["thoughts add nothing", "curriculum teaches the direct route", "reads the name as well"]
    assert world(tmp_path, 0.79, 0.45) == ["thoughts help", "curriculum alone does not help", "thoughts help it read the name"]
    assert world(tmp_path, 0.95)[:2] == ["partial", "curriculum teaches the direct route"]
    assert world(tmp_path, 0.84)[:2] == ["thoughts help", "partial"]
    assert world(tmp_path, 0.975, n=7) == ["not evaluable"] * 3


def test_real_round_11_records_load():
    root = os.path.join(os.path.dirname(HERE), "results_r11")
    r = A.analyze(os.path.join(root, "none"), root)
    assert r["n_runs"] == 0 and r["H13a"]["outcome"] == "not evaluable"
