"""Round 14 (PREREG_R14.md): does GPT-2 keep using its thoughts once it is no longer forced to?

Round 12's task (level A), model and measures. Two arms, paired by seed, that see the same problems for the same
number of epochs in the same stages:

  F  forced first. Phase 1 is recipe 2 of EXPLORE_FORCED.md: at stage k the first k written steps are replaced by k
     thoughts, and from stage 1 on the name, everything after it and <start> are hidden from every later position.
     In stage 1 the share of examples that hide it rises from 10% to 100% over ten epochs. A stage ends when accuracy
     with the name hidden reaches 0.90 on 500 separate questions. A run that hits a stage's cap is stuck and ends.
  O  open. Phase 1 repeats the stages of the F run with the same seed, epoch by epoch, with nothing hidden.
  Both  phase 2: 20 epochs, 5 thoughts, no written step, nothing hidden; the learning rate is constant for 10 epochs
     and then decays linearly to 0 over 10.

Usage: python src/r14.py --arm F --seed 1400 --root results_r14 --model_dir GPT2 --model_root M
       python src/r14.py --smoke --root results_r14/smoke --model_dir GPT2 --model_root M     (stores no measure of use)
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_forced as E  # noqa: E402
import r12 as M  # noqa: E402
import r12_data as D  # noqa: E402
from r11_coconut import git_commit, lr_at, rng_state, set_rng_state  # noqa: E402

ARMS, SEEDS, SMOKE_SEED, LEVEL, RECIPE = ("F", "O"), list(range(1400, 1416)), 994, "A", 2
SIZES = {"caps": [E.CAPS[k] for k in range(M.T + 1)], "mastered": E.MASTERED, "const": 10, "decay": 10, "probe_every": 2,
         "n_graphs": M.N_GRAPHS, "n_probe": E.N_HELD, "n_held": M.N_HELD, "n_long": M.N_LONG}
SMOKE = dict(SIZES, mastered=0.0, const=1, decay=1, n_graphs=256, n_probe=20, n_held=50, n_long=10)


def record_path(root, arm, seed):
    return os.path.join(root, arm, f"{arm}_s{seed}.json")


def next_epoch(st, sz, schedule):
    """(phase, stage, share of examples that hide the name) of the coming epoch, or None when training is over."""
    done = len(st["schedule"])
    if schedule is not None and done < len(schedule):                    # O repeats F's stages, open
        return 1, schedule[done][0], 0.0
    if schedule is None and not st["learned"]:
        return 1, st["stage"], (0.0 if st["stage"] == 0 else E.share_hidden(RECIPE, st["stage"], st["in_stage"]))
    return (2, M.T, 0.0) if st["phase2"] < sz["const"] + sz["decay"] else None


def advance(st, acc, share, sz):
    """F's rule after an epoch of phase 1: next stage, learned, or stuck."""
    k = st["stage"]
    st["in_stage"] += 1
    if acc >= sz["mastered"] and (k == 0 or share == 1.0):
        st["learned"] = k == M.T
        st["stage"], st["in_stage"] = min(k + 1, M.T), 0
    elif st["in_stage"] >= sz["caps"][k]:
        st["outcome"] = f"stuck at stage {k}"


def swaps(model, fmt, qs, hidden=False):
    s = M.swap_test(model, fmt, qs, hidden)
    return {x: s[x] for x in ("n_both_correct", "isr", "isr_any")}


def train(arm, seed, root, tok, model_dir=None, config=None, model_root=None, micro=32, precision="bf16", device="cuda",
          batch=M.BATCH, shard=M.SHARD, sizes=None, level=LEVEL, smoke=False, log=print):
    """One run; resumes from its last finished epoch."""
    sz, name, rec_path = sizes or SIZES, f"{arm}_s{seed}", record_path(root, arm, seed)
    model_root = model_root or os.path.join(root, "models")
    ckpt, final = (os.path.join(model_root, arm, f"{name}.{x}.pt") for x in ("ckpt", "final"))
    for p in (rec_path, ckpt):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(rec_path):
        log(f"{name}: record exists; nothing to do")
        with open(rec_path) as f:
            return json.load(f)
    schedule = None
    if arm == "O":
        with open(record_path(root, "F", seed)) as f:
            forced = json.load(f)
        assert forced["outcome"] == "learned", "O runs only for seeds whose F run learned the task"
        schedule = [x for x in forced["train"]["schedule"] if x[2] == 1]
    model, fmt = M.build_model("pretrained", seed, tok, model_dir, config).to(device), M.Fmt(tok)
    kind = device.split(":")[0]
    amp = ((lambda: torch.autocast(kind, dtype=torch.bfloat16)) if precision == "bf16" else (lambda: torch.autocast(kind, enabled=False)))
    st = {"stage": 0, "in_stage": 0, "learned": False, "phase2": 0, "outcome": None, "schedule": [], "acc": [], "losses": [],
          "sec": [], "probes": [], "resumed_at_epoch": []}
    torch.manual_seed(seed)
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert (c["sizes"], c["level"], c["schedule"]) == (sz, level, schedule), "checkpoint from another configuration"
        model.load_state_dict(c["model"])
        set_rng_state(c["rng"])
        st = c["state"]
        st["resumed_at_epoch"].append(len(st["schedule"]))
        log(f"{name}: resumed at epoch {len(st['schedule'])}")
    check, per_epoch = D.dataset(E.HELD, sz["n_probe"], level)[1], 2 * sz["n_graphs"] // batch
    while st["outcome"] is None and (todo := next_epoch(st, sz, schedule)):
        t0, (phase, k, share), epoch = time.time(), todo, len(st["schedule"])
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=M.WD)
        qs, r, losses = M.epoch_questions(seed, epoch, sz["n_graphs"], level), random.Random(f"hide {seed} {epoch}"), []
        for b in range(per_epoch):
            opt.zero_grad(set_to_none=True)
            v = E.step(model, fmt, qs[b * batch:(b + 1) * batch], k, [r.random() < share for _ in range(batch)], False,
                       micro, amp, device, batch, shard)
            assert v == v, f"NaN loss at epoch {epoch} step {b}"
            if phase == 2:
                for g in opt.param_groups:
                    g["lr"] = lr_at(st["phase2"], b, per_epoch, sz["const"], sz["const"] + sz["decay"])
            opt.step()
            losses.append(round(v, 5))
        model.eval()
        hidden = arm == "F" and phase == 1 and k >= 1
        acc = M.accuracy(model, fmt, check, k, k, hidden)
        st["schedule"].append([k, share, phase])
        st["acc"].append(acc)
        st["losses"].append(losses)
        if phase == 2:
            st["phase2"] += 1
            if st["phase2"] % sz["probe_every"] == 0:
                st["probes"].append({"phase2_epoch": st["phase2"], "acc": acc, "swap": swaps(model, fmt, check)})
        elif arm == "F":
            advance(st, acc, share, sz)
        if phase == 1 and (st["learned"] or (arm == "O" and epoch + 1 == len(schedule))):       # end of phase 1
            st["probes"].append({"phase2_epoch": 0, "acc": M.accuracy(model, fmt, check, M.T, M.T), "swap": swaps(model, fmt, check),
                                 **({"acc_hidden": acc, "swap_hidden": swaps(model, fmt, check, True)} if arm == "F" else {})})
        st["sec"].append(round(time.time() - t0, 1))
        torch.save({"model": model.state_dict(), "rng": rng_state(), "state": st, "sizes": sz, "level": level, "schedule": schedule}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        log(f"{name} epoch {epoch + 1} phase {phase} stage {k} hidden {share:.1f} loss {sum(losses) / len(losses):.4f} acc {acc:.3f} sec {st['sec'][-1]:.0f}")
    outcome = st["outcome"] or "learned"
    import transformers
    rec = {"round": 14, "arm": arm, "seed": seed, "level": level, "smoke": smoke, "sizes": sz, "outcome": outcome, "steps_per_epoch": per_epoch,
           "precision_train": precision, "commit": git_commit(), "torch": torch.__version__, "transformers": transformers.__version__,
           "job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "train": st}
    if outcome == "learned":
        torch.save(model.state_dict(), final)
        m = M.measure(model, fmt, level, False, sz["n_held"], sz["n_long"])
        if smoke:                                          # which measures ran, and how long they took; no value
            m, st["probes"] = {"measures_ran": sorted(m), "measure_sec": m["measure_sec"], "identity_patch_ok": m["identity_patch_ok"]}, len(st["probes"])
        rec.update(m)
    with open(rec_path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(rec_path + ".tmp", rec_path)
    os.remove(ckpt)
    log(f"{name} done: {outcome}" + (f", accuracy {rec['acc_gen']:.3f}" if "acc_gen" in rec else ""))
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--root", required=True)
    p.add_argument("--model_dir", required=True, help="local copy of openai-community/gpt2")
    p.add_argument("--model_root", required=True)
    a = p.parse_args()
    assert (a.arm is None and a.seed is None) if a.smoke else (a.arm in ARMS and a.seed in SEEDS), "not a run of this round"
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for arm in ARMS if a.smoke else (a.arm,):
        train(arm, SMOKE_SEED if a.smoke else a.seed, a.root, GPT2TokenizerFast.from_pretrained(a.model_dir), model_dir=a.model_dir,
              model_root=a.model_root, sizes=SMOKE if a.smoke else None, smoke=a.smoke,
              log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
