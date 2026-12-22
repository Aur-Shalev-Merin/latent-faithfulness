"""Tests for the added round 11 analysis (src/posthoc_r11.py), on CPU with test_r11's tiny model and data."""
import json
import os
import sys
from argparse import Namespace

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
pytest.importorskip("transformers")
import posthoc_r11 as H  # noqa: E402
import r11_coconut as R  # noqa: E402
from test_r11 import DATA, rows, run_tiny, tiny_config, tiny_model, tok  # noqa: E402,F401


def graph(edges, root, target, neg):
    return {"idx_to_symbol": ["A", "B", "u", "v", "w", "x", "y"], "edges": edges, "root": root,
            "target": target, "neg_target": neg}


def test_rule_ignores_the_asked_person():
    e = [[0, 2], [2, 3], [3, 4], [1, 5], [5, 6]]  # A -> u -> v -> w (3 hops); B -> x -> y (2 hops)
    assert H.rule_outcome(graph(e, 0, 4, 6)) == "right"   # asked about A
    assert H.rule_outcome(graph(e, 1, 6, 4)) == "wrong"   # same graph, asked about B
    assert H.rule_outcome(graph(e[:2] + e[3:], 0, 3, 6)) == "tie"


def test_twins_mirror_the_rule(rows):  # noqa: F811
    qs = H.questions(rows)
    assert len(qs) == 2 * len(rows)
    flip = {"right": "wrong", "wrong": "right", "tie": "tie"}
    for a, b in zip(qs[:len(rows)], qs[len(rows):]):
        assert H.rule_outcome(b) == flip[H.rule_outcome(a)]
        assert R.options(a) == R.options(b)[::-1]


def test_strata():
    d = dict(twin=True, rule="wrong", hops=3)
    assert H.stratum(d) == "twin, rule wrong, 3+ hops"
    assert H.stratum(dict(d, hops=2)) == "twin, rule wrong, 1-2 hops"
    assert H.stratum(dict(d, rule="tie")) == "twin, tie" and H.stratum(dict(d, rule="tie", hops=1)) is None
    assert H.stratum(dict(d, twin=False, rule="right")) == "original, rule right"
    assert H.stratum(dict(d, twin=False)) is None


def test_margins_match_forced_choice(rows, tok):  # noqa: F811
    model, fmt = tiny_model(tok), R.Fmt(tok)
    for k, th in ((6, True), (0, True), (0, False)):
        assert [m > 0 for m in H.margins(model, fmt, rows[:6], k, th, 4)] == \
            R.accuracy_choice(model, fmt, rows[:6], k, th)


def test_summaries_of_ideal_answerers():
    """A name-blind model follows the rule; a reasoner is always right."""
    base = [("right", "wrong", 4, 3), ("right", "wrong", 4, 2), ("tie", "tie", 3, 3), ("tie", "tie", 4, 4)]
    desc = [dict(twin=False, rule=a, hops=h, split="valid") for a, _, h, _ in base]
    desc += [dict(twin=True, rule=b, hops=h, split="valid") for _, b, _, h in base]
    blind = [1, 1, 1, -1, -1, -1, -1, 1]      # the same option for both twins of every pair
    s = H.summarize_run({"margin": {"full": blind}}, desc)
    assert s["same_option"]["full"]["all"] == 1 and s["both_right"]["full"]["all"] == 0
    assert s["acc"]["full"]["twin, rule wrong, 3+ hops"] == 0 and "removal" not in s
    m = {"full": [1] * 8, "markers_only": [1] * 7 + [-1], "question_only": [1] * 8}
    s = H.summarize_run({"margin": m}, desc)
    assert s["same_option"]["full"]["all"] == 0 and s["both_right"]["full"]["tie, 3+ hops"] == 1
    assert s["removal"]["markers_only"]["twin valid"] == {"n": 4, "lost": 1, "gained": 0}


def test_reading_thresholds():
    assert [H.reading(x) for x in (0.9, 0.89, 0.51, 0.5)] == \
        ["mostly reads the name", "mixed", "mixed", "mostly the shortcut"]


def test_run_and_summarize_end_to_end(rows, tok, tmp_path, monkeypatch):  # noqa: F811
    """Saved models reproduce the per-problem forced choice in their records."""
    for arm in ("PB", "PC"):
        run_tiny(tmp_path, arm, rows, tok)
    monkeypatch.setattr(transformers_mod(), "GPT2TokenizerFast", type("T", (), {"from_pretrained": staticmethod(lambda d: tok)}))
    build = R.build_model
    monkeypatch.setattr(R, "build_model", lambda init, s, t, d: build(init, s, t, config=tiny_config(tok)))
    monkeypatch.setattr(R, "load_split", lambda d, s: {"valid": rows[16:20], "test": rows[20:24]}[s])
    a = Namespace(root=str(tmp_path), data_dir="", model_dir="", model_root=str(tmp_path / "models"), device="cpu")
    H.run(a)
    for arm in ("PB", "PC"):
        rec = json.load(open(tmp_path / "posthoc" / f"{arm}_s1100.json"))
        assert rec["n_differ_from_record"] == 0 and len(rec["margin"]["full"]) == 16
    monkeypatch.setattr(H.statistics, "mean", lambda xs: (lambda v: sum(v) / len(v) if v else 0.0)(list(xs)))
    H.summarize(a)
    assert set(json.load(open(tmp_path / "posthoc_r11.json"))["arms"]) == {"PB", "PC"}


def transformers_mod():
    import transformers
    return transformers


@pytest.mark.skipif(not DATA, reason="R11_DATA_DIR not set")
def test_real_strata_sizes():
    v, t = R.load_split(DATA, "valid"), R.load_split(DATA, "test")
    d = H.describe(R.heldout(v, t), 300)
    n = {s: sum(H.stratum(x) == s for x in d) for s in H.STRATA}
    assert n == {"original, rule right": 703, "original, tie": 95, "twin, tie": 94,
                 "twin, rule wrong, 3+ hops": 133, "twin, rule wrong, 1-2 hops": 570}
