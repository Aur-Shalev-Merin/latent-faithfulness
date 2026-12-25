"""Round 13 (PREREG_R13.md): Coconut's curriculum without the thoughts, on ProsQA.

Arm PZ is round 11's arm PC (pretrained GPT-2, Coconut's curriculum) with every thought left out. At stage k
the first k written steps are removed and nothing replaces them:

    question\\n <start> <end> steps[k:] ### answer <eos>

Seeds, initial weights, data order, epochs, stages, optimiser, extra epochs and measures are those of round 11,
so stage 0 (epochs 0-4) is the same computation as PC's. The training pieces come from r11_coconut.py.

Usage: python src/r13.py --seed 1100 --root results_r13 --data_dir DIR --model_dir GPT2 --model_root DIR
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import posthoc_r11 as H  # noqa: E402
import r11_coconut as R  # noqa: E402

ARM = "PZ"


class NoThoughts(R.Fmt):
    """Round 11's layout with markers and no thoughts. `skip` written steps are left out, whatever number of
    thoughts the caller names (always 0 here)."""
    skip = 0

    def example(self, row, k, thoughts, answer=None):
        assert k == 0
        return super().example(row, self.skip, True, answer)


def measure(model, fmt, held, n_valid, chunk=50):
    """In the final format (every step removed), in fp32: greedy and forced-choice accuracy on the 800
    held-out problems, and forced choice on their twins, by the groups of the round 11 shortcut analysis."""
    model.eval()
    fmt.skip = R.MAX_STAGE
    ans = R.generate(model, fmt, held, 0, True, chunk=chunk * 2)
    m = H.margins(model, fmt, H.questions(held), 0, True, chunk)
    n, desc = len(held), H.describe(held, n_valid)
    s = H.summarize_run({"margin": {"full": m}}, desc) if n > 100 else None
    return {"n_heldout": n, "acc_gen": sum(a == r["answer"] for a, r in zip(ans, held)) / n,
            "acc_choice": sum(x > 0 for x in m[:n]) / n, "acc_choice_partners": sum(x > 0 for x in m[n:]) / n,
            "margin": m, "strata": s and {k: v["full"] for k, v in s.items()}}


def train(seed, root, data, tok, model_dir=None, config=None, model_root=None, micro=32, precision="bf16",
          device="cuda", epochs=R.TOTAL_EPOCHS, coconut_epochs=R.EPOCHS, batch=R.BATCH, shard=R.SHARD,
          steps_per_epoch=None, chunk=50, log=print):
    """One run; resumes from its last finished epoch. The loop is r11_coconut.train's, for this format."""
    train_rows, valid, test = data
    held, name = R.heldout(valid, test), f"{ARM}_s{seed}"
    model_root = model_root or os.path.join(root, "models")
    for d in (root, model_root):
        os.makedirs(os.path.join(d, ARM), exist_ok=True)
    ckpt, final, rec_path = (os.path.join(model_root, ARM, name + ".ckpt.pt"),
                             os.path.join(model_root, ARM, name + ".final.pt"), os.path.join(root, ARM, name + ".json"))
    if os.path.exists(rec_path):
        log(f"{name}: record exists; nothing to do")
        with open(rec_path) as f:
            return json.load(f)
    model = R.build_model("pretrained", seed, tok, model_dir, config).to(device)
    fmt, kind = NoThoughts(tok), device.split(":")[0]
    amp = ((lambda: torch.autocast(kind, dtype=torch.bfloat16)) if precision == "bf16"
           else (lambda: torch.autocast(kind, enabled=False)))
    per_epoch = steps_per_epoch or len(train_rows) // batch
    state = {"epoch": 0, "losses": [], "valid": [], "events": [], "resumed_at_epoch": [], "sec_train": 0.0,
             "at_coconut_end": None}
    torch.manual_seed(seed)
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        R.set_rng_state(ck["rng"])
        state = ck["state"]
        state["resumed_at_epoch"].append(state["epoch"])
        log(f"{name}: resumed at epoch {state['epoch']}")
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=R.LR, weight_decay=R.WD)
        fmt.skip = R.n_latent("coconut", epoch)            # as many steps go as Coconut would replace
        order = R.epoch_order(seed, epoch, len(train_rows))
        for b in range(per_epoch):
            rows = [train_rows[i] for i in order[b * batch:(b + 1) * batch]]
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    v = R.train_step(model, fmt, rows, 0, True, micro, amp, device, batch, shard)
                    break
                except torch.OutOfMemoryError:
                    assert micro > 1
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro //= 2
                    state["events"].append({"epoch": epoch, "step": b, "event": f"out of memory; micro-batch {micro}"})
            assert v == v, f"NaN loss at epoch {epoch} step {b}"
            for g in opt.param_groups:
                g["lr"] = R.lr_at(epoch, b, per_epoch, coconut_epochs, epochs)
            opt.step()
            state["losses"].append(round(v, 5))
        state["sec_train"] += time.time() - t0
        e = epoch + 1
        model.eval()
        if e % R.EVAL_EVERY == 0 or e == epochs:
            ans = R.generate(model, fmt, valid, 0, True, chunk=chunk * 2)
            state["valid"].append({"epoch": e, "skip": fmt.skip,
                                   "acc_gen": sum(a == r["answer"] for a, r in zip(ans, valid)) / len(valid)})
        if e == coconut_epochs:
            fmt.skip = R.MAX_STAGE
            ans = R.generate(model, fmt, held, 0, True, chunk=chunk * 2)
            state["at_coconut_end"] = {"epoch": e, "acc_gen": sum(a == r["answer"] for a, r in zip(ans, held)) / len(held)}
        state["epoch"] = e
        torch.save({"model": model.state_dict(), "rng": R.rng_state(), "state": state}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        log(f"{name} epoch {e}/{epochs} steps removed {fmt.skip} loss={sum(state['losses'][-per_epoch:]) / per_epoch:.4f} "
            f"sec={time.time() - t0:.0f}")
    torch.save(model.state_dict(), final)
    import transformers
    rec = {"round": 13, "arm": ARM, "seed": seed, "epochs": epochs, "coconut_epochs": coconut_epochs,
           "steps_per_epoch": per_epoch, "micro_batch_final": micro, "precision_train": precision, "commit": R.git_commit(),
           "torch": torch.__version__, "transformers": transformers.__version__, "job": os.environ.get("SLURM_JOB_ID"),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "train": state}
    rec.update(measure(model, fmt, held, len(valid), chunk))
    with open(rec_path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(rec_path + ".tmp", rec_path)
    os.remove(ckpt)
    log(f"{name} done")
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=R.SEEDS)
    p.add_argument("--root", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--model_root", required=True)
    a = p.parse_args()
    from transformers import GPT2TokenizerFast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    train(a.seed, a.root, tuple(R.load_split(a.data_dir, s) for s in ("train", "valid", "test")),
          GPT2TokenizerFast.from_pretrained(a.model_dir), model_dir=a.model_dir, model_root=a.model_root,
          log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
