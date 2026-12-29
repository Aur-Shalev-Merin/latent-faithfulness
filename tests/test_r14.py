"""Round 14: training (src/r14.py, on CPU with test_r12's tiny model), decision rules and launcher."""
import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
pytest.importorskip("transformers")
import analyze_r14 as A  # noqa: E402
import explore_forced as E  # noqa: E402
import grid_r14 as G  # noqa: E402
import r12 as M  # noqa: E402
import r14 as R  # noqa: E402
from test_r12 import config, tok  # noqa: E402,F401

U, MID, B = 0.95, 0.5, 0.02
TINY = dict(R.SIZES, mastered=0.0, const=2, decay=2, n_graphs=4, n_probe=2, n_held=3, n_long=2)


def tiny(root, tok, arm="F", sizes=TINY, log=lambda m: None, **kw):  # noqa: F811
    return R.train(arm, 1400, str(root), tok, config=config(tok), micro=4, precision="fp32", device="cpu", batch=8, shard=4,
                   sizes=sizes, level="B", log=log, **kw)


@pytest.fixture(autouse=True)
def short_answers(monkeypatch):
    """Untrained models never stop writing; 6 tokens are enough here (test_r12 covers full-length decoding)."""
    monkeypatch.setattr(M.generate, "__defaults__", (False, 6, 100))


# ---------------------------------------------------------------------------------------------------- training

def test_settings_are_those_of_recipe_2():
    assert R.SIZES["caps"] == [15, 25, 15, 15, 15, 15] and R.SIZES["mastered"] == 0.90 and R.SIZES["n_probe"] == 250
    assert R.RECIPE == 2 and R.LEVEL == "A" and len(R.SEEDS) == 16
    used = set(M.SEEDS) | set(M.PILOT_SEED.values()) | {E.SEED} | set(range(1100, 1110))
    assert not used & set(R.SEEDS + [R.SMOKE_SEED])
    streams = {s * 100003 + e + i for s in R.SEEDS for e in range(120) for i in (0, 1)}
    assert not streams & {M.HELD_SEED, E.HELD, M.LONG_SEED + 6, M.LONG_SEED + 7} and M.HELD_SEED != E.HELD


def follow(accs, sizes=R.SIZES):
    st, it, log = {"stage": 0, "in_stage": 0, "learned": False, "phase2": 0, "outcome": None, "schedule": []}, iter(accs), []
    while st["outcome"] is None and not st["learned"]:
        _, k, share = R.next_epoch(st, sizes, None)
        log.append((k, round(share, 1)))
        st["schedule"].append([k, share, 1])
        R.advance(st, next(it), share, sizes)
    return st, log


def test_forced_schedule_matches_recipe_2s_run():
    """The accuracies of the exploration's run give the same stages and shares; caps end a run."""
    with open(os.path.join(os.path.dirname(HERE), "results_forced", "recipe_2.json")) as f:
        real = json.load(f)["log"]
    st, log = follow([x["acc"] for x in real])
    assert st["learned"] and log == [(x["stage"], round(x["share_hidden"], 1)) for x in real]
    st, log = follow([0.95] + [0.95] * 9 + [0.5] * 16)
    assert st["outcome"] == "stuck at stage 1" and len(log) == 26 and not st["learned"]      # 0.95 before all are hidden is not enough
    assert follow([0.5] * 15)[0]["outcome"] == "stuck at stage 0"
    st, log = follow([0.95] * 14 + [0.89] * 15)
    assert st["outcome"] == "stuck at stage 5" and len(log) == 29


def test_smoke_settings_reach_the_end():
    st, log = follow([0.0] * 15, R.SMOKE)
    assert st["learned"] and len(log) == 15


def test_arms_differ_only_in_what_is_hidden(tok, tmp_path, monkeypatch):  # noqa: F811
    calls, real = [], E.step

    def step(model, fmt, qs, k, hidden, *a):
        calls.append((k, [q["visible"] + q["asked"] for q in qs], sum(hidden)))
        return real(model, fmt, qs, k, hidden, *a)
    monkeypatch.setattr(E, "step", step)
    f = tiny(tmp_path, tok)
    nf = len(calls)
    o = tiny(tmp_path, tok, "O")
    cf, co = calls[:nf], calls[nf:]
    assert [c[:2] for c in cf] == [c[:2] for c in co]                                         # same stages, same problems
    assert all(c[2] == 0 for c in co) and all(c[2] == 0 for c in cf[-4:])                     # phase 2 is open in both
    assert [c[2] for c in cf if c[0] == 0] == [0] and all(c[2] == 8 for c in cf[11:15])        # hidden in all, stages 2-5
    assert [x[0] for x in f["train"]["schedule"]] == [0] + [1] * 10 + [2, 3, 4, 5] + [5] * 4 == [x[0] for x in o["train"]["schedule"]]
    assert [p["phase2_epoch"] for p in f["train"]["probes"]] == [0, 2, 4] == [p["phase2_epoch"] for p in o["train"]["probes"]]
    assert "swap_hidden" in f["train"]["probes"][0] and "swap_hidden" not in o["train"]["probes"][0]
    assert {"swap", "node_swap", "removed", "ablations", "longer"} <= set(f) and f["identity_patch_ok"] and o["identity_patch_ok"]


def test_stuck_run_is_recorded_and_has_no_partner(tok, tmp_path):  # noqa: F811
    r = tiny(tmp_path, tok, sizes=dict(TINY, mastered=1.1, caps=[2] * 6))
    assert r["outcome"] == "stuck at stage 0" and "swap" not in r and len(r["train"]["acc"]) == 2
    with pytest.raises(AssertionError):
        tiny(tmp_path, tok, "O")


@pytest.mark.parametrize("arm,stop_at", [("F", 5), ("F", 17), ("O", 16)])
def test_resume_equals_uninterrupted(tok, tmp_path, arm, stop_at):  # noqa: F811
    for d in ("a", "b"):
        if arm == "O":
            tiny(tmp_path / d, tok)

    def stop(m):
        if f"epoch {stop_at} " in m:
            raise KeyboardInterrupt
    a = tiny(tmp_path / "a", tok, arm)
    with pytest.raises(KeyboardInterrupt):
        tiny(tmp_path / "b", tok, arm, log=stop)
    b = tiny(tmp_path / "b", tok, arm)
    assert b["train"]["resumed_at_epoch"] == [stop_at] and a["train"]["losses"] == b["train"]["losses"] and a["swap"] == b["swap"]
    x, y = (torch.load(tmp_path / d / "models" / arm / f"{arm}_s1400.final.pt") for d in "ab")
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_smoke_stores_no_measure(tok, tmp_path):  # noqa: F811
    r = tiny(tmp_path, tok, smoke=True)
    assert "node_swap" in r["measures_ran"] and "swap" not in r and "acc_gen" not in r and "isr_any" not in json.dumps(r)


# ---------------------------------------------------------------------------------------------- rules and launcher

def rec(isr=B, acc=0.97, both=1800, step=0.0, ident=True):
    return {"outcome": "learned", "acc_gen": acc, "both_twins_right": acc, "identity_patch_ok": ident,
            "swap": {"isr_any": isr, "n_both_correct": both, "isr": {"1": isr}}, "removed": {}, "ablations": {}, "longer": {},
            "node_swap": {"score": step}, "train": {"schedule": [[0, 0, 1]], "resumed_at_epoch": [],
                                                    "probes": [{"phase2_epoch": 0, "acc": acc, "swap": {"isr_any": isr}}]}}


STUCK = {"outcome": "stuck at stage 5", "train": {}}


def put(root, arm, rs):
    os.makedirs(os.path.join(root, arm), exist_ok=True)
    for s, r in zip(R.SEEDS, rs):
        if r is not None:
            with open(R.record_path(root, arm, s), "w") as f:
                json.dump(r, f)


def grid(root, f, o, **kw):
    put(root, "F", [rec(x, **kw) if x is not None else STUCK for x in f])
    put(root, "O", [rec(x) if x is not None else None for x in o])
    return A.analyze(root)


def test_predicted_world(tmp_path):
    r = grid(str(tmp_path), [U] * 14 + [B] * 2, [B] * 16, step=0.9)
    assert [r[h]["outcome"] for h in ("H14a", "H14b", "H14c")] == ["supported"] * 3 and r["identity_patch_ok"] and r["gate"]["passed"]


@pytest.mark.parametrize("f,o,want", [
    ([U] * 7 + [B] * 3 + [None] * 6, [B] * 10, "supported"), ([U] * 3 + [B] * 7 + [None] * 6, [B] * 10, "falsified"),
    ([U] * 4 + [B] * 6 + [None] * 6, [B] * 10, "partial"), ([U] * 10 + [MID] * 6, [B] * 16, "partial"),
    ([U] * 16, [U] * 12 + [B] * 4, "use without forcing"), ([U] * 16, [U] * 11 + [B] * 5, "supported"),
    ([U] * 7 + [None] * 9, [B] * 7, "not evaluable"), ([B] * 16, [B] * 16, "falsified")])
def test_h14a(tmp_path, f, o, want):
    assert grid(str(tmp_path), f, o)["H14a"]["outcome"] == want


def test_h14b_and_c(tmp_path):
    root = str(tmp_path)
    for o, want in (([B] * 12 + [MID] * 4, "supported"), ([U] * 5 + [B] * 11, "falsified"), ([U] * 4 + [B] * 12, "partial")):
        assert grid(root, [U] * 16, o)["H14b"]["outcome"] == want
    assert grid(root, [U] * 16, [B] * 16, step=0.5)["H14c"]["outcome"] == "falsified"
    assert grid(root, [U] * 4 + [B] * 12, [B] * 16, step=0.9)["H14c"]["outcome"] == "not evaluable"


def test_failed_gate_leaves_nothing_evaluable(tmp_path):
    r = grid(str(tmp_path), [U] * 7 + [None] * 9, [], step=0.9)
    assert not r["gate"]["passed"] and [r[h]["outcome"] for h in ("H14a", "H14b", "H14c")] == ["not evaluable"] * 3


def test_unconverged_runs_drop_out(tmp_path):
    root = str(tmp_path)
    grid(root, [U] * 16, [B] * 16)
    put(root, "O", [rec(B, acc=0.89)] * 9)
    r = A.analyze(root)
    assert r["H14a"]["n"] == 7 and r["H14a"]["outcome"] == r["H14b"]["outcome"] == "not evaluable"


def test_gate_and_launcher(tmp_path):
    root = str(tmp_path)
    assert "--array=" + ",".join(map(str, range(16))) in G.command("F", root) and G.command("smoke", root)[-1] == "smoke"
    for f in ([rec()] * 15, [rec()] * 7 + [STUCK] * 9, [rec()] * 15 + [rec(ident=False)]):
        put(root, "F", f)
        with pytest.raises(AssertionError):
            G.command("O", root)                    # unfinished; too few learned; a failed identity check
    put(root, "F", [STUCK] + [rec()] * 8 + [STUCK] * 7)
    assert "--array=1,2,3,4,5,6,7,8" in G.command("O", root) and G.command("O", root)[-1] == "O"
    assert "isr" not in json.dumps(A.gate(root))
