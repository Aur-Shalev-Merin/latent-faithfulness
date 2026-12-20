"""Timing and infrastructure tests for GPT-2 with Coconut-style continuous thoughts on ProsQA.

Off-grid only (seeds 990-999). This script logs step time, peak GPU memory and training loss. It
computes no accuracy, no swap-test outcome and no use measure. The optional swap-timing pass
runs the forward passes and greedy decoding a swap test needs, then discards the outputs
without comparing them to anything, and reports only the time taken.

Format and hyperparameters follow the ProsQA config of github.com/facebookresearch/coconut (MIT
license): at stage k the first k steps become k latent thoughts and later steps stay written
("question\\n<start>[latent]*k<end>steps[k:]### answer<eos>"). Every ProsQA example has 3 to 6
steps, so stage 6 has no written steps. AdamW at lr 1e-4, weight decay 0.01, effective batch 128
(4 GPUs x 32 in that repo, here gradient accumulation), 5 epochs per stage up to stage 6, 50
epochs, optimizer reset at each new stage. The code is our own. Questions are left-padded so the
thoughts line up across the batch, and logits are computed only where there are labels.

Checkpoints hold model, optimizer, step and RNG states. The data order is a function of
(seed, epoch), so a resumed run sees the same batches as an uninterrupted one. On SIGUSR1 (sent by
Slurm via --signal) the run saves after the current optimizer step and exits with code 99.
"""
import argparse
import json
import os
import random
import signal
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

STOP = {"flag": False}
EPOCHS_PER_STAGE, MAX_STAGE = 5, 6


def on_usr1(signum, frame):
    STOP["flag"] = True


def stage_of(args, step, steps_per_epoch):
    if args.stage != "coconut":
        return int(args.stage)
    return min((step // steps_per_epoch) // EPOCHS_PER_STAGE, MAX_STAGE)


def epoch_order(seed, epoch, n):
    order = list(range(n))
    random.Random(seed * 100003 + epoch).shuffle(order)
    return order


def batch_indices(args, step, n):
    per_epoch = n // args.batch_size
    epoch, b = divmod(step, per_epoch)
    order = epoch_order(args.seed, epoch, n)
    return order[b * args.batch_size:(b + 1) * args.batch_size]


def encode_rows(rows, tok, ids, mode, k):
    """Returns (prefix, suffix) token lists: the prefix ends at <start> (or is the whole prompt),
    the suffix starts at <end> (or at the answer) and carries all labels except its first token."""
    out = []
    for r in rows:
        q = tok.encode(r["question"] + "\n")
        ans = tok.encode("### " + r["answer"]) + [tok.eos_token_id]
        if mode == "nothought":
            out.append((q[:-1], q[-1:] + ans))
        else:
            steps = [t for s in r["steps"][k:] for t in tok.encode(s + "\n")]
            out.append((q + [ids["start"]], [ids["end"]] + steps + ans))
    return out


def make_batch(pairs, pad, device):
    nq, na = max(len(p) for p, _ in pairs), max(len(s) for _, s in pairs)
    q = torch.tensor([[pad] * (nq - len(p)) + p for p, _ in pairs], device=device)
    qm = torch.tensor([[0] * (nq - len(p)) + [1] * len(p) for p, _ in pairs], device=device)
    a = torch.tensor([s + [pad] * (na - len(s)) for _, s in pairs], device=device)
    am = torch.tensor([[1] * len(s) + [0] * (na - len(s)) for _, s in pairs], device=device)
    return q, qm, a, am


def run_latents(body, q, qm, n_latent, after_mask, patch=None):
    """Question pass, then n_latent passes that feed the last hidden state back as the next input.
    patch: optional (j, tensor) replacing thought j (1-based) before it is fed back.
    Returns (last output, mask, positions, end, thoughts)."""
    emb = body.wte
    mask = torch.cat([qm, qm.new_ones(qm.shape[0], n_latent), after_mask], 1)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    end = q.shape[1]
    out = body(inputs_embeds=emb(q), attention_mask=mask[:, :end], position_ids=pos[:, :end],
               use_cache=True)
    thoughts = []
    for j in range(1, n_latent + 1):
        thought = out.last_hidden_state[:, -1:, :]
        if patch is not None and patch[0] == j:
            thought = patch[1]
        thoughts.append(thought)
        out = body(inputs_embeds=thought, attention_mask=mask[:, :end + 1],
                   position_ids=pos[:, end:end + 1], past_key_values=out.past_key_values,
                   use_cache=True)
        end += 1
    return out, mask, pos, end, thoughts


def coconut_loss(model, q, qm, a, am, n_latent):
    body = model.transformer
    out, mask, pos, end, _ = run_latents(body, q, qm, n_latent, am)
    out = body(inputs_embeds=body.wte(a), attention_mask=mask, position_ids=pos[:, end:],
               past_key_values=out.past_key_values, use_cache=False)
    logits = model.lm_head(out.last_hidden_state[:, :-1])
    labels = a[:, 1:].masked_fill(am[:, 1:] == 0, -100)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)


@torch.no_grad()
def swap_timing(model, tok, ids, rows, args, device, amp):
    """Runs the compute of one swap-test pass (thought j=1, all pairs) and discards the outputs."""
    model.eval()
    body, k, new = model.transformer, args.n_latent_eval, 16
    rng = random.Random(args.seed + 7)
    pairs = [(rng.randrange(len(rows)), rng.randrange(len(rows))) for _ in range(args.swap_pairs)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for st in range(0, len(pairs), args.swap_chunk):
        chunk = pairs[st:st + args.swap_chunk]
        A = make_batch(encode_rows([rows[a] for a, _ in chunk], tok, ids, "coconut", k), tok.eos_token_id, device)
        B = make_batch(encode_rows([rows[b] for _, b in chunk], tok, ids, "coconut", k), tok.eos_token_id, device)
        with amp():
            _, _, _, _, thB = run_latents(body, B[0], B[1], k, B[1][:, :0])
            out, mask, pos, end, _ = run_latents(body, A[0], A[1], k, A[1].new_ones(len(chunk), 1 + new),
                                                patch=(1, thB[0]))
            nxt = torch.full((len(chunk), 1), ids["end"], device=device)
            past = out.past_key_values
            for t in range(new):  # greedy decoding from <end>, fixed length, no early stop
                o = body(inputs_embeds=body.wte(nxt), attention_mask=mask[:, :end + 1],
                         position_ids=pos[:, end:end + 1], past_key_values=past, use_cache=True)
                past, end = o.past_key_values, end + 1
                nxt = model.lm_head(o.last_hidden_state[:, -1:]).argmax(-1)
        del nxt  # outputs are discarded: no decoding, no comparison
    torch.cuda.synchronize()
    model.train()
    return time.perf_counter() - t0


def rng_state():
    return {"py": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def save_ckpt(path, model, opt, step, stage, args):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "stage": stage, "rng": rng_state(), "args": vars(args)}, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, help="JSON written at the end (or at a stop)")
    p.add_argument("--seed", type=int, default=990)
    p.add_argument("--steps", type=int, default=50, help="optimizer steps in total")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--mode", choices=["coconut", "nothought"], default="coconut")
    p.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    p.add_argument("--stage", default="6", help="fixed stage 0-6, or 'coconut' for the schedule")
    p.add_argument("--warmup", type=int, default=5, help="steps left out of the timing summary")
    p.add_argument("--ckpt", default="", help="checkpoint file; resumed from if it exists")
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--swap-pairs", type=int, default=0, help="time a swap-test pass after training")
    p.add_argument("--swap-chunk", type=int, default=100)
    p.add_argument("--n-latent-eval", type=int, default=6)
    args = p.parse_args()
    assert args.batch_size % args.micro_batch == 0
    assert torch.cuda.is_available(), "no GPU visible"
    assert 990 <= args.seed <= 999, "this script is for off-grid seeds 990-999 only"
    signal.signal(signal.SIGUSR1, on_usr1)
    device = "cuda"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    if args.init == "pretrained":
        model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    else:
        model = GPT2LMHeadModel(GPT2Config.from_pretrained("openai-community/gpt2"))
    tok.add_tokens(["<|start-latent|>", "<|end-latent|>"])
    model.resize_token_embeddings(len(tok))  # default mean resizing, as in the smoke test (False broke the model)
    ids = dict(zip(["start", "end"], tok.convert_tokens_to_ids(["<|start-latent|>", "<|end-latent|>"])))
    model.to(device).train()
    new_opt = lambda: torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    opt = new_opt()
    amp = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.precision == "bf16"
           else (lambda: torch.autocast("cuda", enabled=False)))

    with open(args.data) as f:
        rows = json.load(f)
    per_epoch = len(rows) // args.batch_size

    start_step, prev_stage, resumed_from = 0, None, None
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step, prev_stage, resumed_from = ck["step"], ck["stage"], ck["step"]
        random.setstate(ck["rng"]["py"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())  # map_location moved these to the GPU
        torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
        print(f"resumed from checkpoint at step {start_step}", flush=True)

    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu={gpu.name} mem={gpu.total_memory / 2**30:.1f}GiB torch={torch.__version__} "
          f"transformers={transformers.__version__} job={os.environ.get('SLURM_JOB_ID')} "
          f"args={json.dumps(vars(args))}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    log, events, stopped = [], [], False
    step = start_step
    while step < args.steps:
        stage = stage_of(args, step, per_epoch)
        if prev_stage is not None and stage != prev_stage:
            opt = new_opt()  # Coconut's reset_optimizer
        prev_stage = stage
        n_latent = 0 if args.mode == "nothought" else stage
        idx = batch_indices(args, step, len(rows))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            opt.zero_grad(set_to_none=True)
            value, qlen, n_micro = 0.0, 0, args.batch_size // args.micro_batch
            for m in range(n_micro):
                sub = [rows[i] for i in idx[m * args.micro_batch:(m + 1) * args.micro_batch]]
                q, qm, a, am = make_batch(encode_rows(sub, tok, ids, args.mode, n_latent),
                                          tok.eos_token_id, device)
                with amp():
                    loss = coconut_loss(model, q, qm, a, am, n_latent) / n_micro
                loss.backward()
                value += loss.item()
                qlen = max(qlen, q.shape[1] + n_latent + a.shape[1])
            opt.step()
        except torch.OutOfMemoryError:
            assert args.micro_batch > 1
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            args.micro_batch //= 2
            events.append({"step": step, "event": f"out of memory, micro-batch now {args.micro_batch}"})
            print(events[-1], flush=True)
            torch.cuda.reset_peak_memory_stats()
            continue
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert value == value, f"NaN loss at step {step}"
        log.append({"step": step, "stage": stage, "loss": value, "sec": dt, "seq_len": qlen})
        print(f"step {step:4d} stage {stage} loss {value:.4f} sec {dt:.3f} seq_len {qlen}", flush=True)
        step += 1
        if args.ckpt and (STOP["flag"] or (args.ckpt_every and step % args.ckpt_every == 0)):
            save_ckpt(args.ckpt, model, opt, step, stage, args)
            print(f"checkpoint saved at step {step}", flush=True)
        if STOP["flag"]:
            stopped = True
            print(f"SIGUSR1: stopping after step {step}", flush=True)
            break

    timed = [r["sec"] for r in log if r["step"] >= start_step + args.warmup]
    summary = {
        "gpu": gpu.name, "gpu_mem_gib": gpu.total_memory / 2**30, "job": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__, "transformers": transformers.__version__, "args": vars(args),
        "resumed_from_step": resumed_from, "stopped_by_signal": stopped, "last_step": step,
        "events": events, "steps_per_epoch": per_epoch,
        "sec_per_step_mean": statistics.mean(timed) if timed else None,
        "sec_per_step_median": statistics.median(timed) if timed else None,
        "sec_per_step_max": max(timed) if timed else None,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    if args.swap_pairs and not stopped:
        summary["swap_timing_sec"] = swap_timing(model, tok, ids, rows, args, device, amp)
        summary["swap_timing_note"] = (f"{args.swap_pairs} pairs, thought j=1, chunks of "
                                       f"{args.swap_chunk}, 16 greedy tokens; outputs discarded")
    print(json.dumps(summary, indent=1), flush=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "steps": log}, f, indent=1)
    sys.exit(99 if stopped else 0)


if __name__ == "__main__":
    main()
