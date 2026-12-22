"""Round 11, added analysis on the saved final models (PREREG_R11_ERRATA.md, Sections 4 and 6). No
training. Not preregistered; it was designed after the interim look at the aggregate twin accuracies and
before any per-problem twin result was seen.

ProsQA can be answered without reading who is asked about. The name-blind rule: choose the option that
is farther from the people of the graph (for each option, the largest shortest-path distance from any
person who reaches it). Every held-out problem has a twin, the same text with another person asked about
and the opposite answer (r11_coconut.partner). This script scores each saved model on all 800 originals
and 800 twins, by forced choice, with its thoughts and with them removed, and sorts the questions by
whether the rule is right, wrong or tied, and by the hops from the asked person to the answer. Training
answers are always 3 to 6 hops away, so twins 1 or 2 hops away are unfamiliar as well as hard for the rule.

  python src/posthoc_r11.py run --data_dir D --model_dir GPT2_DIR --model_root MODELS   (one GPU; resumable)
  python src/posthoc_r11.py summarize --data_dir D
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import r11_coconut as R  # noqa: E402

RUN_ARMS = ["PB", "PC", "PN", "PW"]
MIN_LOST = 10  # errata, Section 4 C
STRATA = ("original, rule right", "original, tie", "twin, tie", "twin, rule wrong, 3+ hops",
          "twin, rule wrong, 1-2 hops")


def rule_outcome(row):
    """'right', 'wrong' or 'tie': the name-blind rule's result on this question."""
    ds = [R.distances(row, p) for p in R.persons(row)]
    t, n = (max(d.get(x, -1) for d in ds) for x in (row["target"], row["neg_target"]))
    return "right" if t > n else "wrong" if t < n else "tie"


def questions(held):
    """The 800 originals, then their 800 twins (the partners used in training-time measurement)."""
    return list(held) + [b for _, b in R.swap_pairs(held)[0::2]]


def describe(held, n_valid):
    out = []
    qs = questions(held)
    for i, q in enumerate(qs):
        out.append({"twin": i >= len(held), "pair": i % len(held), "rule": rule_outcome(q),
                    "hops": R.distances(q, q["root"])[q["target"]],
                    "split": "valid" if i % len(held) < n_valid else "test"})
    return out


def stratum(d):
    if not d["twin"]:
        return {"right": STRATA[0], "tie": STRATA[1]}.get(d["rule"])
    if d["rule"] == "tie":
        return STRATA[2] if d["hops"] >= 3 else None
    if d["rule"] == "wrong":
        return STRATA[3] if d["hops"] >= 3 else STRATA[4]
    return None


@torch.no_grad()
def margins(model, fmt, rows, k, thoughts, chunk=50):
    """Score of the right option minus score of the wrong one, per question."""
    out = []
    for sl in R.chunks(len(rows), chunk):
        sub = rows[sl]
        cands = [[R.answer_text(r, o) for o in R.options(r)] for r in sub]
        sc, _ = R.choice_scores(model, fmt, sub, cands, k, thoughts)
        out += (sc[:, 0] - sc[:, 1]).tolist()
    return out


def score_model(model, fmt, arm, held, chunk=50):
    model.eval()
    qs = questions(held)
    if R.ARMS[arm]["schedule"] == "nothought":
        return {"margin": {"full": margins(model, fmt, qs, 0, False, chunk)}}
    m = {"full": margins(model, fmt, qs, R.MAX_STAGE, True, chunk),
         "markers_only": margins(model, fmt, qs, 0, True, chunk),
         "question_only": margins(model, fmt, qs, 0, False, chunk)}
    rec = {"margin": m}
    lost = [i for i in range(len(held)) if m["full"][i] > 0 and not m["markers_only"][i] > 0]
    rec["lost_originals"] = lost
    if len(lost) >= MIN_LOST:
        sub = [held[i] for i in lost]
        pairs = R.swap_pairs(held)
        rec["lost_swap"] = R.swap_test(model, fmt, [pairs[2 * i] for i in lost], chunk=chunk, gen=False)
        rec["lost_readout"] = R.readout(model, fmt, sub, chunk=chunk)
    return rec


def run(a):
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(a.model_dir)
    held = R.heldout(R.load_split(a.data_dir, "valid"), R.load_split(a.data_dir, "test"))
    out_dir = os.path.join(a.root, "posthoc")
    os.makedirs(out_dir, exist_ok=True)
    missing = []
    for arm in RUN_ARMS:
        for s in R.SEEDS:
            name = f"{arm}_s{s}"
            out, w = os.path.join(out_dir, name + ".json"), os.path.join(a.model_root, arm, name + ".final.pt")
            rec_path = os.path.join(a.root, arm, name + ".json")
            if os.path.exists(out):
                continue
            if not (os.path.exists(w) and os.path.exists(rec_path)):
                missing.append(name)
                continue
            t0 = time.time()
            model = R.build_model("random", s, tok, a.model_dir)
            model.load_state_dict(torch.load(w, map_location="cpu"))
            model.to(a.device)
            rec = score_model(model, R.Fmt(tok), arm, held)
            with open(rec_path) as f:
                old = json.load(f)["correct_choice"]
            new = [x > 0 for x in rec["margin"]["full"][:len(held)]]
            rec.update({"arm": arm, "seed": s, "sec": time.time() - t0, "commit": R.git_commit(),
                        "n_differ_from_record": sum(x != y for x, y in zip(new, old))})
            with open(out + ".tmp", "w") as f:
                json.dump(rec, f)
            os.replace(out + ".tmp", out)
            print(f"{name} done in {rec['sec']:.0f} s; {rec['n_differ_from_record']} of {len(held)} originals "
                  "scored differently from the record", flush=True)
            del model
    print("missing:", missing or "none")


def summarize_run(rec, desc):
    """Accuracy per stratum and input format; how often a pair gets one and the same option (name
    ignored) or both answers right (name read); losses and gains when thoughts are removed."""
    n = len(desc) // 2
    ok = {f: [x > 0 for x in m] for f, m in rec["margin"].items()}
    out = {"acc": {}, "same_option": {}, "both_right": {}}
    groups = {"all": range(n),
              "tie, 3+ hops": [i for i in range(n) if stratum(desc[i + n]) == STRATA[2]],
              "rule splits, 3+ hops": [i for i in range(n) if stratum(desc[i + n]) == STRATA[3]],
              "rule splits, 1-2 hops": [i for i in range(n) if stratum(desc[i + n]) == STRATA[4]]}
    for f, v in ok.items():
        out["acc"][f] = {s: statistics.mean(v[i] for i, d in enumerate(desc) if stratum(d) == s) for s in STRATA}
        # the twin's right option is the original's wrong one, so one right and one wrong = same option
        out["same_option"][f] = {g: statistics.mean(v[i] != v[i + n] for i in ix) for g, ix in groups.items()}
        out["both_right"][f] = {g: statistics.mean(v[i] and v[i + n] for i in ix) for g, ix in groups.items()}
    if "markers_only" in ok:
        out["removal"] = {}
        for f in ("markers_only", "question_only"):
            out["removal"][f] = {
                f"{part} {sp}": {"n": len(ix), "lost": sum(ok["full"][i] and not ok[f][i] for i in ix),
                                 "gained": sum(ok[f][i] and not ok["full"][i] for i in ix)}
                for part, tw in (("original", False), ("twin", True)) for sp in ("valid", "test")
                for ix in [[i for i, d in enumerate(desc) if d["twin"] == tw and d["split"] == sp]]}
    return out


def reading(x):
    """Section 6 of the errata, applied to PC's mean accuracy on twins the rule gets wrong, 3+ hops."""
    return "mostly reads the name" if x >= 0.90 else "mostly the shortcut" if x <= 0.50 else "mixed"


def summarize(a):
    valid, test = R.load_split(a.data_dir, "valid"), R.load_split(a.data_dir, "test")
    desc = describe(R.heldout(valid, test), len(valid))
    res = {"n_by_stratum": {s: sum(stratum(d) == s for d in desc) for s in STRATA}, "runs": {}, "arms": {}}
    for arm in RUN_ARMS:
        runs = {}
        for s in R.SEEDS:
            p = os.path.join(a.root, "posthoc", f"{arm}_s{s}.json")
            if os.path.exists(p):
                with open(p) as f:
                    rec = json.load(f)
                runs[s] = summarize_run(rec, desc)
                runs[s]["n_differ_from_record"] = rec["n_differ_from_record"]
                runs[s]["n_lost_originals"] = len(rec.get("lost_originals", []))
        if not runs:
            continue
        res["runs"][arm] = runs
        res["arms"][arm] = {"n_runs": len(runs)}
        for key in ("acc", "same_option", "both_right"):
            first = next(iter(runs.values()))[key]
            res["arms"][arm][key] = {
                f: {g: {"mean": statistics.mean(r[key][f][g] for r in runs.values()),
                        "min": min(r[key][f][g] for r in runs.values()),
                        "max": max(r[key][f][g] for r in runs.values())} for g in first[f]} for f in first}
    if "PC" in res["arms"]:
        x = res["arms"]["PC"]["acc"]["full"][STRATA[3]]["mean"]
        res["reading_PC"] = {"mean_acc": x, "n_runs": res["arms"]["PC"]["n_runs"], "reading": reading(x)}
    with open(os.path.join(a.root, "posthoc_r11.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(res["n_by_stratum"])
    for arm, r in res["arms"].items():
        print(f"\n{arm} ({r['n_runs']} runs)")
        for f in r["acc"]:
            print(f"  {f}: " + "; ".join(f"{g} {v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"
                                         for g, v in r["acc"][f].items()))
            print("    both twins right: " + "; ".join(f"{g} {v['mean']:.3f}" for g, v in r["both_right"][f].items()))
    print("\nreading:", res.get("reading_PC"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--root", default=os.path.join(ROOT, "results_r11"))
    p.add_argument("--data_dir", required=True)
    p.add_argument("--model_dir")
    p.add_argument("--model_root")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
