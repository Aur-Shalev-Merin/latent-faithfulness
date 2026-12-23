"""Decision rules and gates of round 12 on synthetic records."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
pytest.importorskip("transformers")
import analyze_r12 as A  # noqa: E402
import grid_r12 as G  # noqa: E402

U, M_, B = 0.95, 0.5, 0.02


def rec(isr=B, acc=0.97, both=1800, step=0.0, hidden_acc=0.95, ident=True, level="A"):
    return {"level": level, "acc_gen": acc, "both_twins_right": acc, "identity_patch_ok": ident, "sizes": {"phase1": 45},
            "swap": {"isr_any": isr, "n_both_correct": both, "isr": {"1": isr}}, "removed": {}, "ablations": {},
            "node_swap": {"score": step}, "longer": {},
            "train": {"probes": [{"epoch": 45, "acc_gen": hidden_acc}], "resumed_at_epoch": [], "events": []}}


def put(root, arm, rs, seeds=A.SEEDS):
    os.makedirs(os.path.join(root, arm), exist_ok=True)
    for s, r in zip(seeds, rs):
        with open(os.path.join(root, arm, f"{arm}_s{s}.json"), "w") as f:
            json.dump(r, f)


def pilots(root, level="A", f=0.97, o=0.97, d=0.97, hidden=0.95, ident=True):
    for arm, acc in (("F", f), ("O", o), ("D", d)):
        put(os.path.join(root, "pilot", level), arm, [rec(acc=acc, hidden_acc=hidden, ident=ident)], [A.PILOT_SEED[level]])


def grid(root, f, o, d=None, step=0.0, **kw):
    pilots(root)
    put(root, "F", [rec(x, step=step, **kw) for x in f])
    put(root, "O", [rec(x) for x in o])
    if d is not None:
        put(root, "D", [rec(x) for x in d])
    return A.analyze(root)


def test_predicted_world(tmp_path):
    r = grid(str(tmp_path), [U] * 9 + [B], [B] * 10, [B] * 10, step=0.9)
    assert [r[h]["outcome"] for h in ("H12a", "H12b", "H12c", "H12d")] == ["supported"] * 4
    assert r["level"] == "A" and r["one_level"] and r["identity_patch_ok"]


@pytest.mark.parametrize("f,o,want", [
    ([U] * 3 + [B] * 7, [B] * 10, "falsified"), ([U] * 7 + [B] * 3, [B] * 10, "supported"),
    ([U] * 6 + [B] * 4, [B] * 10, "partial"), ([U] * 8 + [B] * 2, [U] * 7 + [B] * 3, "use without forcing"),
    ([U] * 8 + [B] * 2, [U] * 5 + [B] * 5, "partial")])
def test_h12a(tmp_path, f, o, want):
    assert grid(str(tmp_path), f, o)["H12a"]["outcome"] == want


def test_h12b(tmp_path):
    root = str(tmp_path)
    assert grid(root, [U] * 7 + [B] * 3, [B] * 10)["H12b"]["outcome"].startswith("not run")
    assert grid(root, [U] * 5 + [B] * 5, [B] * 10, [B] * 10)["H12b"]["outcome"] == "supported"   # d = 0.5, p = 1/32
    assert grid(root, [U] * 4 + [B] * 6, [B] * 10, [B] * 10)["H12b"]["outcome"] == "partial"
    assert grid(root, [U] * 5 + [B] * 5, [B] * 10, [U] * 4 + [B] * 6)["H12b"]["outcome"] == "falsified"


def test_h12c(tmp_path):
    f = [U] * 10
    for o, want in (([B] * 7 + [M_] * 3, "supported"), ([U] * 4 + [B] * 6, "falsified"), ([U] * 3 + [B] * 7, "partial")):
        assert grid(str(tmp_path), f, o)["H12c"]["outcome"] == want


def test_h12d(tmp_path):
    root = str(tmp_path)
    assert grid(root, [U] * 10, [B] * 10, step=0.5)["H12d"]["outcome"] == "falsified"     # must exceed 0.5
    assert grid(root, [U] * 4 + [B] * 6, [B] * 10, step=0.9)["H12d"]["outcome"] == "not evaluable"
    put(root, "F", [rec(U, step=x) for x in [0.9] * 5 + [0.1] * 5])
    assert A.analyze(root)["H12d"]["outcome"] == "partial"


def test_unconverged_runs_drop_out(tmp_path):
    root = str(tmp_path)
    grid(root, [U] * 10, [B] * 10)
    put(root, "O", [rec(B, acc=0.89)] * 3 + [rec(B)] * 7)
    r = A.analyze(root)
    assert r["H12a"]["n"] == 7 and r["H12a"]["outcome"] == r["H12c"]["outcome"] == "not evaluable"
    assert not A.converged(rec(both=99)) and A.converged(rec(acc=0.90, both=100))


def test_gates_and_launcher(tmp_path):
    root = str(tmp_path)
    assert len(G.commands("pilot", "A", root)) == 3 and G.commands("pilot", "A", root)[0][-3:] == ["F", "A", "995"]
    for what, level in (("grid", None), ("pilot", "B")):
        with pytest.raises(AssertionError):
            G.commands(what, level, root)                      # nothing has been run
    pilots(root)
    assert [c[-2:] for c in G.commands("grid", None, root)] == [["F", "A"], ["O", "A"], ["D", "A"]]
    with pytest.raises(AssertionError):
        G.commands("pilot", "B", root)                         # level A passed
    pilots(root, d=0.6)
    assert [c[-2] for c in G.commands("grid", None, root)] == ["F", "O"]
    for bad in ({"f": 0.89}, {"o": 0.89}, {"hidden": 0.89}):
        pilots(root, **bad)
        assert A.choose_level(root)[0] is None and G.commands("pilot", "B", root)[0][-3:] == ["F", "B", "996"]
    pilots(root, "B")
    assert A.choose_level(root)[0] == "B" and G.commands("grid", None, root)[0][-2:] == ["F", "B"]
    pilots(root, "B", o=0.5)
    with pytest.raises(AssertionError):
        G.commands("grid", None, root)                         # both levels failed: the round stops
    pilots(root, ident=False)
    pilots(root, "B")
    assert A.choose_level(root)[0] is None                     # a failed identity check is not a reason for level B
