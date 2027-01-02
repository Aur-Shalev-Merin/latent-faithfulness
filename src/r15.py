"""Round 15 (PREREG_R15.md): does forced use of thoughts last when GPT-2 trains much longer?

Takes the 12 forced-first models of round 14 that learned the task, as saved at the end of round 14, and goes on training
them in the same way: 5 thoughts, no written step, nothing hidden, new problems in every epoch. 80 epochs at the constant
learning rate, then 10 in which it falls linearly to 0. Counting round 14's 20, each model ends with 110 epochs in which
nothing forces it to use its thoughts.

Before training, the loaded model is tested on the 500 questions of round 14's last check and must reproduce what round 14
recorded. If it does not, the run stops and trains nothing.

Usage: python src/r15.py --seed 1400 --root results_r15 --root14 results_r14 --models14 M14 --model_dir GPT2 --model_root M
       python src/r15.py --smoke --root results_r15/smoke --model_dir GPT2 --model_root M     (stores no measure of use)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_forced as E  # noqa: E402
import r12 as M  # noqa: E402
import r12_data as D  # noqa: E402
import r14 as R  # noqa: E402
from r11_coconut import git_commit, lr_at, rng_state, set_rng_state  # noqa: E402

SEEDS = [1400, 1401, 1402, 1403, 1406, 1407, 1408, 1410, 1411, 1412, 1413, 1414]      # round 14's F runs that learned the task
SIZES = {"const": 80, "decay": 10, "every_const": 5, "every_decay": 2, "n_graphs": M.N_GRAPHS, "n_probe": E.N_HELD,
         "n_held": M.N_HELD, "n_long": M.N_LONG}
SMOKE = dict(SIZES, const=1, decay=1, every_const=1, every_decay=1, n_graphs=256, n_probe=20, n_held=50, n_long=10)
TOLERANCE = {"acc": 0.01, "isr_any": 0.02, "n_both_correct": 10}


def record_path(root, seed):
    return os.path.join(root, "runs", f"F_s{seed}.json")


def model14_path(models14, seed):
    return os.path.join(models14, "F", f"F_s{seed}.final.pt")


def probe_epochs(sz):
    c, d = sz["const"], sz["decay"]
    return list(range(sz["every_const"], c + 1, sz["every_const"])) + list(range(c + sz["every_decay"], c + d + 1, sz["every_decay"]))


def probe(model, fmt, check, epoch):
    """On round 14's 500 check questions: accuracy, the swap test, and the forced choice with every thought removed."""
    model.eval()
    return {"epoch": epoch, "acc": M.accuracy(model, fmt, check, M.T, M.T), "swap": R.swaps(model, fmt, check),
            "without_thoughts": M.right(model, fmt, check, k=0).float().mean().item()}


def start_check(found, rec14):
    """Does the loaded model reproduce round 14's last check? A smoke record holds only the accuracy."""
    last = rec14["train"]["probes"]
    want = {"acc": rec14["train"]["acc"][-1]}
    if isinstance(last, list):
        want.update({k: last[-1]["swap"][k] for k in ("isr_any", "n_both_correct")})
    got = {"acc": found["acc"], **{k: found["swap"][k] for k in ("isr_any", "n_both_correct")}}
    return {"want": want, "got": {k: got[k] for k in want}, "ok": all(abs(got[k] - v) <= TOLERANCE[k] + 1e-9 for k, v in want.items())}


def train(seed, root, tok, root14, models14, model_dir=None, config=None, model_root=None, micro=32, precision="bf16", device="cuda",
          batch=M.BATCH, shard=M.SHARD, sizes=None, level=R.LEVEL, smoke=False, log=print):
    """One run; resumes from its last finished epoch."""
    sz, name, rec_path = sizes or SIZES, f"F_s{seed}", record_path(root, seed)
    model_root = model_root or os.path.join(root, "models")
    ckpt, final = (os.path.join(model_root, f"{name}.{x}.pt") for x in ("ckpt", "final"))
    for p in (rec_path, ckpt):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(rec_path):
        log(f"{name}: record exists; nothing to do")
        with open(rec_path) as f:
            return json.load(f)
    with open(R.record_path(root14, "F", seed)) as f:
        rec14 = json.load(f)
    assert rec14["outcome"] == "learned" and rec14["level"] == level, "only forced-first runs of round 14 that learned the task"
    before = len(rec14["train"]["schedule"])                    # epochs already trained; the stream of new problems goes on from here
    model, fmt = M.build_model("pretrained", seed, tok, model_dir, config).to(device), M.Fmt(tok)
    kind = device.split(":")[0]
    amp = ((lambda: torch.autocast(kind, dtype=torch.bfloat16)) if precision == "bf16" else (lambda: torch.autocast(kind, enabled=False)))
    check, per_epoch, todo = D.dataset(E.HELD, sz["n_probe"], level)[1], 2 * sz["n_graphs"] // batch, probe_epochs(sz)
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert (c["sizes"], c["level"], c["before"]) == (sz, level, before), "checkpoint from another configuration"
        model.load_state_dict(c["model"])
        set_rng_state(c["rng"])
        st = c["state"]
        st["resumed_at_epoch"].append(st["epoch"])
        log(f"{name}: resumed at epoch {st['epoch']}")
    else:
        model.load_state_dict(torch.load(model14_path(models14, seed), map_location="cpu", weights_only=True))
        first = probe(model, fmt, check, 0)
        ok = start_check(first, rec14)
        log(f"{name}: start check {'passed' if ok['ok'] else 'FAILED'}")
        assert ok["ok"], f"the loaded model does not reproduce round 14's record: {ok}"
        st = {"epoch": 0, "losses": [], "sec": [], "probes": [first], "resumed_at_epoch": [], "start_check": ok}
        torch.manual_seed(15 * 10 ** 6 + seed)                  # dropout; not the stream round 14 used
    total = sz["const"] + sz["decay"]
    for epoch in range(st["epoch"], total):
        t0, losses = time.time(), []
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=M.WD)
        qs = M.epoch_questions(seed, before + epoch, sz["n_graphs"], level)
        for b in range(per_epoch):
            opt.zero_grad(set_to_none=True)
            v = E.step(model, fmt, qs[b * batch:(b + 1) * batch], M.T, [False] * batch, False, micro, amp, device, batch, shard)
            assert v == v, f"NaN loss at epoch {epoch} step {b}"
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch, b, per_epoch, sz["const"], total)
            opt.step()
            losses.append(round(v, 5))
        st["losses"].append(losses)
        st["epoch"] = epoch + 1
        if epoch + 1 in todo:
            st["probes"].append(probe(model, fmt, check, epoch + 1))
        st["sec"].append(round(time.time() - t0, 1))
        torch.save({"model": model.state_dict(), "rng": rng_state(), "state": st, "sizes": sz, "level": level, "before": before}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        log(f"{name} epoch {epoch + 1}/{total} loss {sum(losses) / len(losses):.4f} sec {st['sec'][-1]:.0f}"
            + (f" acc {st['probes'][-1]['acc']:.3f}" if epoch + 1 in todo else ""))
    torch.save(model.state_dict(), final)
    import transformers
    rec = {"round": 15, "arm": "F", "seed": seed, "level": level, "smoke": smoke, "sizes": sz, "epochs_before": before, "steps_per_epoch": per_epoch,
           "precision_train": precision, "commit": git_commit(), "torch": torch.__version__, "transformers": transformers.__version__,
           "job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "train": st}
    m = M.measure(model, fmt, level, False, sz["n_held"], sz["n_long"])
    if smoke:                                                  # which measures ran, and how long they took; no value
        m = {"measures_ran": sorted(m), "measure_sec": m["measure_sec"], "identity_patch_ok": m["identity_patch_ok"]}
        st["probes"], st["start_check"] = len(st["probes"]), st["start_check"]["ok"]
    rec.update(m)
    with open(rec_path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(rec_path + ".tmp", rec_path)
    os.remove(ckpt)
    log(f"{name} done" + (f": accuracy {rec['acc_gen']:.3f}" if "acc_gen" in rec else ""))
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--root", required=True)
    p.add_argument("--root14", help="round 14's records")
    p.add_argument("--models14", help="round 14's saved models")
    p.add_argument("--model_dir", required=True, help="local copy of openai-community/gpt2")
    p.add_argument("--model_root", required=True)
    a = p.parse_args()
    assert a.seed is None if a.smoke else (a.seed in SEEDS and a.root14 and a.models14), "not a run of this round"
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    tok, kw = GPT2TokenizerFast.from_pretrained(a.model_dir), {"model_dir": a.model_dir}

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    if a.smoke:                                                # a toy round-14 model first, then the toy continuation
        r14, m14 = os.path.join(a.root, "r14"), os.path.join(a.model_root, "r14")
        R.train("F", R.SMOKE_SEED, r14, tok, model_root=m14, sizes=R.SMOKE, smoke=True, log=log, **kw)
        train(R.SMOKE_SEED, a.root, tok, r14, m14, model_root=a.model_root, sizes=SMOKE, smoke=True, log=log, **kw)
    else:
        train(a.seed, a.root, tok, a.root14, a.models14, model_root=a.model_root, log=log, **kw)


if __name__ == "__main__":
    main()
