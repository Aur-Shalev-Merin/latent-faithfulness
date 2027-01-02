"""Round 15: continued training (src/r15.py, on CPU with test_r12's tiny model), decision rules and launcher."""
import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
pytest.importorskip("transformers")
import analyze_r14 as A14  # noqa: E402
import analyze_r15 as A  # noqa: E402
import explore_forced as E  # noqa: E402
import grid_r15 as G  # noqa: E402
import r12 as M  # noqa: E402
import r14 as R  # noqa: E402
import r15 as N  # noqa: E402
from test_r12 import config, tok  # noqa: E402,F401
from test_r14 import TINY as TINY14, tiny as tiny14  # noqa: E402

U, MID, B = 0.95, 0.5, 0.02
TINY = dict(N.SIZES, const=4, decay=2, every_const=2, every_decay=1, n_graphs=4, n_probe=TINY14["n_probe"], n_held=3, n_long=2)


@pytest.fixture(autouse=True)
def short_answers(monkeypatch):
    """Untrained models never stop writing; 6 tokens are enough here (test_r12 covers full-length decoding)."""
    monkeypatch.setattr(M.generate, "__defaults__", (False, 6, 100))


def tiny(root, tok, root14, seed=1400, log=lambda m: None, **kw):  # noqa: F811
    return N.train(seed, str(root), tok, str(root14), os.path.join(str(root14), "models"), config=config(tok), micro=4, precision="fp32",
                   device="cpu", batch=8, shard=4, sizes=TINY, level="B", log=log, **kw)


# ---------------------------------------------------------------------------------------------------- settings

def test_seeds_and_problems():
    """The seeds are round 14's learned ones, and no problem was seen before or is in a test set."""
    g = A14.gate(os.path.join(ROOT, "results_r14"))
    assert N.SEEDS == g["learned"] and len(N.SEEDS) == 12
    old, new = set(), set()
    for s in N.SEEDS:
        with open(R.record_path(os.path.join(ROOT, "results_r14"), "F", s)) as f:
            before = len(json.load(f)["train"]["schedule"])
        old |= {s * 100003 + e for e in range(before)}
        new |= {s * 100003 + e for e in range(before, before + 90)}
    assert len(new) == 12 * 90 and not new & old and not new & {M.HELD_SEED, E.HELD, M.LONG_SEED + 6, M.LONG_SEED + 7}


def test_sizes_and_probes():
    assert (N.SIZES["const"], N.SIZES["decay"], N.SIZES["n_probe"], N.SIZES["n_graphs"]) == (80, 10, R.SIZES["n_probe"], R.SIZES["n_graphs"])
    p = N.probe_epochs(N.SIZES)
    assert p == list(range(5, 81, 5)) + [82, 84, 86, 88, 90] and set(A.EARLY + A.LATE + A.END) <= set(p)
    assert max(A.LATE) == N.SIZES["const"] and max(A.END) == N.SIZES["const"] + N.SIZES["decay"]


# ---------------------------------------------------------------------------------------------------- training

def test_continues_round_14(tok, tmp_path, monkeypatch):  # noqa: F811
    """Starts from the saved weights, goes on with new problems, hides nothing, and lowers the rate only at the end."""
    r14 = tiny14(tmp_path / "r14", tok)
    before, calls, rates, real = len(r14["train"]["schedule"]), [], [], E.step

    def step(model, fmt, qs, k, hidden, *a):
        if not calls:
            saved = torch.load(N.model14_path(tmp_path / "r14" / "models", 1400))
            now = model.state_dict()
            assert all(torch.equal(saved[x], now[x]) for x in saved)
        calls.append((k, [q["visible"] + q["asked"] for q in qs], sum(hidden)))
        return real(model, fmt, qs, k, hidden, *a)

    class Opt(torch.optim.AdamW):
        def step(self, *a, **kw):
            rates.append(self.param_groups[0]["lr"])
            return super().step(*a, **kw)
    monkeypatch.setattr(E, "step", step)
    monkeypatch.setattr(torch.optim, "AdamW", Opt)
    r = tiny(tmp_path / "r15", tok, tmp_path / "r14")
    want = [[q["visible"] + q["asked"] for q in M.epoch_questions(1400, before + e, 4, "B")] for e in range(6)]
    assert [c[1] for c in calls] == want and all(c[0] == M.T and c[2] == 0 for c in calls) and r["epochs_before"] == before
    assert rates == pytest.approx([1e-4] * 4 + [1e-4, 0.5e-4])
    assert [p["epoch"] for p in r["train"]["probes"]] == [0, 2, 4, 5, 6] and r["train"]["start_check"]["ok"]
    assert r["train"]["probes"][0]["swap"] == r14["train"]["probes"][-1]["swap"] and "without_thoughts" in r["train"]["probes"][0]
    assert {"swap", "node_swap", "removed", "ablations", "longer"} <= set(r) and r["identity_patch_ok"]


def test_wrong_model_is_refused(tok, tmp_path):  # noqa: F811
    """If the record does not fit the loaded model, nothing is trained and nothing is stored."""
    tiny14(tmp_path / "r14", tok)
    path = R.record_path(str(tmp_path / "r14"), "F", 1400)
    with open(path) as f:
        rec = json.load(f)
    rec["train"]["probes"][-1]["swap"]["isr_any"] += 0.03
    with open(path, "w") as f:
        json.dump(rec, f)
    with pytest.raises(AssertionError, match="does not reproduce"):
        tiny(tmp_path / "r15", tok, tmp_path / "r14")
    assert not os.path.exists(N.record_path(str(tmp_path / "r15"), 1400)) and not os.listdir(tmp_path / "r15" / "models")


def test_start_check_tolerances():
    rec = {"train": {"acc": [0.5, 0.98], "probes": [{"swap": {"isr_any": 0.76, "n_both_correct": 490}}]}}

    def ok(acc=0.98, isr=0.76, n=490):
        return N.start_check({"acc": acc, "swap": {"isr_any": isr, "n_both_correct": n}}, rec)["ok"]
    assert ok() and ok(0.99, 0.78, 480) and not ok(acc=0.968) and not ok(isr=0.73) and not ok(n=479)
    rec["train"]["probes"] = 2                                     # a smoke record keeps no swap score
    assert ok(isr=0.1) and not ok(acc=0.9)


@pytest.mark.parametrize("stop_at", [1, 5])
def test_resume_equals_uninterrupted(tok, tmp_path, stop_at):  # noqa: F811
    tiny14(tmp_path / "r14", tok)

    def stop(m):
        if f"epoch {stop_at}/" in m:
            raise KeyboardInterrupt
    a = tiny(tmp_path / "a", tok, tmp_path / "r14")
    with pytest.raises(KeyboardInterrupt):
        tiny(tmp_path / "b", tok, tmp_path / "r14", log=stop)
    b = tiny(tmp_path / "b", tok, tmp_path / "r14")
    assert b["train"]["resumed_at_epoch"] == [stop_at] and a["train"]["losses"] == b["train"]["losses"] and a["swap"] == b["swap"]
    assert a["train"]["probes"] == b["train"]["probes"]
    x, y = (torch.load(tmp_path / d / "models" / "F_s1400.final.pt") for d in "ab")
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_smoke_stores_no_measure(tok, tmp_path):  # noqa: F811
    tiny14(tmp_path / "r14", tok, smoke=True)
    r = tiny(tmp_path / "r15", tok, tmp_path / "r14", smoke=True)
    assert "node_swap" in r["measures_ran"] and "swap" not in r and "acc_gen" not in r and "isr_any" not in json.dumps(r)
    assert r["train"]["start_check"] is True


def test_smoke_command_end_to_end(tok, tmp_path, monkeypatch):  # noqa: F811
    """The smoke command makes its own toy round 14 model and continues it. Only the size of the model and data is changed."""
    import transformers
    small = {"config": config(tok), "micro": 4, "precision": "fp32", "device": "cpu", "batch": 8, "shard": 4, "level": "B"}
    sizes14, sizes15 = (dict(x, n_graphs=4, n_probe=2, n_held=3, n_long=2) for x in (R.SMOKE, N.SMOKE))
    assert R.SMOKE["n_probe"] == N.SMOKE["n_probe"]                 # the start check compares the same questions
    for mod, sz in ((R, sizes14), (N, sizes15)):
        monkeypatch.setattr(mod, "SMOKE", sz)
        monkeypatch.setattr(mod, "train", lambda *a, _f=mod.train, **kw: _f(*a, **dict(kw, **small, model_dir=None)))
    monkeypatch.setattr(transformers.GPT2TokenizerFast, "from_pretrained", lambda *a, **kw: tok)
    root, models = str(tmp_path / "smoke"), str(tmp_path / "models")
    monkeypatch.setattr(sys, "argv", ["r15.py", "--smoke", "--root", root, "--model_dir", "unused", "--model_root", models])
    N.main()
    with open(N.record_path(root, R.SMOKE_SEED)) as f:
        r = json.load(f)
    assert r["smoke"] and r["train"]["start_check"] is True and r["identity_patch_ok"] and "isr" not in json.dumps(r)
    monkeypatch.setattr(sys, "argv", ["r15.py", "--seed", "1404", "--root", root, "--root14", "x", "--models14", "x", "--model_dir", "x", "--model_root", "x"])
    with pytest.raises(AssertionError, match="not a run of this round"):           # 1404 got stuck in round 14
        N.main()


# ---------------------------------------------------------------------------------------------- rules and launcher

def rec(early=U, late=None, end=None, final=None, acc=0.98, ident=True):
    late = early if late is None else late
    end = late if end is None else end
    final = end if final is None else final
    score = {e: early if e < 40 else late if e <= 80 else end for e in [0] + N.probe_epochs(N.SIZES)}
    return {"acc_gen": acc, "identity_patch_ok": ident, "swap": {"isr_any": final, "n_both_correct": 1900, "isr": {"1": final}}, "removed": {},
            "ablations": {}, "longer": {}, "node_swap": {"score": 0.0},
            "train": {"start_check": {"ok": True}, "resumed_at_epoch": [], "losses": [[0.01]],
                      "probes": [{"epoch": e, "acc": acc, "without_thoughts": 0.8, "swap": {"isr_any": x}} for e, x in score.items()]}}


def outcome(h, rs):
    recs = dict(zip(N.SEEDS, rs))
    return {"a": A.h15a, "b": lambda x: A.change(x, A.EARLY, A.LATE), "c": lambda x: A.change(x, A.LATE, A.END)}[h](recs)["outcome"]


@pytest.mark.parametrize("users,mid,want", [(12, 0, "supported"), (9, 3, "supported"), (8, 4, "partial"), (4, 0, "partial"), (3, 9, "falsified"),
                                            (0, 0, "falsified")])
def test_h15a(users, mid, want):
    assert outcome("a", [rec(U)] * users + [rec(MID)] * mid + [rec(B)] * (12 - users - mid)) == want


@pytest.mark.parametrize("falls,rises,want", [(0, 0, "falsified"), (1, 0, "falsified"), (2, 0, "unclear"), (4, 0, "unclear"), (5, 0, "supported"),
                                              (6, 1, "unclear"), (7, 1, "supported"), (1, 4, "falsified")])
def test_h15b_and_c(falls, rises, want):
    still = 12 - falls - rises
    assert outcome("b", [rec(0.9, 0.5)] * falls + [rec(0.5, 0.9)] * rises + [rec(0.9, 0.81)] * still) == want       # 0.09 is no change
    assert outcome("c", [rec(0.9, 0.9, 0.5)] * falls + [rec(0.5, 0.5, 0.9)] * rises + [rec(0.2, 0.9, 0.9)] * still) == want


def test_round_14s_pattern_would_be_unclear():
    """Section 4 says so: 4 of 12 falling, as in round 14, is too few for the rule."""
    with open(os.path.join(ROOT, "results_r14", "analysis_r14.json")) as f:
        runs = json.load(f)["arms"]["F"]["runs"]
    d = []
    for r in runs.values():
        p = {e: x for e, x, _ in r["isr_any_in_phase2"]}
        d.append(sum(p[e] for e in (16, 18, 20)) / 3 - sum(p[e] for e in (2, 4, 6)) / 3)
    assert (sum(x < -A.CHANGE for x in d), sum(x > A.CHANGE for x in d)) == (4, 0) and A.mcnemar_one_sided(4, 0) == 0.0625


def test_unconverged_runs_drop_out():
    assert outcome("a", [rec(U)] * 7 + [rec(U, acc=0.89)] * 5) == outcome("b", [rec(U)] * 7 + [rec(U, acc=0.89)] * 5) == "not evaluable"
    assert A.h15a(dict(zip(N.SEEDS, [rec(U)] * 6 + [rec(B)] * 2 + [rec(B, acc=0.89)] * 4)))["n"] == 8


def put(root, rs):
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    for s, r in zip(N.SEEDS, rs):
        with open(N.record_path(root, s), "w") as f:
            json.dump(r, f)


def test_analysis_waits_for_all_runs(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_r15.py", "--root", root])
    put(root, [rec()] * 11)
    with pytest.raises(AssertionError, match="11 of 12"):
        A.main()
    assert "isr" not in json.dumps(A.sanity(A.load(root)))
    put(root, [rec(U, U, MID)] * 5 + [rec()] * 7)
    A.main()
    with open(os.path.join(root, "analysis_r15.json")) as f:
        res = json.load(f)
    assert [res[h]["outcome"] for h in ("H15a", "H15b", "H15c")] == ["partial", "falsified", "supported"] and res["round14_users"] == 11
    put(root, [rec(ident=False)])
    A.main()
    assert "SANITY FAILURE" in capsys.readouterr().out


def test_launcher(tmp_path):
    root, models = str(tmp_path / "res"), str(tmp_path / "m")
    os.makedirs(os.path.join(models, "F"))
    for s in N.SEEDS[:-1]:
        with open(N.model14_path(models, s), "wb") as f:
            f.write(b"x" * 20)
    assert G.missing(models, 10) == [1414] and G.missing(models) == N.SEEDS and G.command("smoke", root, models)[-1] == "smoke"
    with pytest.raises(AssertionError, match="1414"):
        G.command("run", root, models, 10)
    with open(N.model14_path(models, 1414), "wb") as f:
        f.write(b"x" * 20)
    with pytest.raises(AssertionError, match="smoke"):
        G.command("run", root, models, 10)
    os.makedirs(os.path.join(root, "smoke", "runs"))
    open(N.record_path(os.path.join(root, "smoke"), R.SMOKE_SEED), "w").close()
    c = G.command("run", root, models, 10)
    assert "--array=0,1,2,3,6,7,8,10,11,12,13,14" in c and c[-1] == "run"
