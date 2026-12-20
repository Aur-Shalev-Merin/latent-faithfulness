"""Timing smoke test: GPT-2 with Coconut-style continuous thoughts on ProsQA.

Not part of any preregistered grid. It logs step time, peak GPU memory and training loss only:
no evaluation, no swap tests, no use measures, no saved weights.

The task format and hyperparameters follow the final latent stage of the ProsQA config in
github.com/facebookresearch/coconut (MIT license): every reasoning step is replaced by six latent
thoughts, batch size 32, AdamW at 1e-4, weight decay 0.01. A 20 GB MIG slice cannot hold a batch of 32 in
fp32, so the batch is split into micro-batches with gradient accumulation. The code here is our own. Unlike that
code, it aligns the thoughts by left-padding the questions and computes logits only for the answer.
"""
import argparse
import json
import random
import statistics
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def make_batch(rows, tok, start_id, end_id, device):
    qs = [tok.encode(r["question"] + "\n") + [start_id] for r in rows]
    ans = [[end_id] + tok.encode("### " + r["answer"]) + [tok.eos_token_id] for r in rows]
    nq, na = max(map(len, qs)), max(map(len, ans))
    pad = tok.eos_token_id
    q = torch.tensor([[pad] * (nq - len(x)) + x for x in qs], device=device)
    qm = torch.tensor([[0] * (nq - len(x)) + [1] * len(x) for x in qs], device=device)
    a = torch.tensor([x + [pad] * (na - len(x)) for x in ans], device=device)
    am = torch.tensor([[1] * len(x) + [0] * (na - len(x)) for x in ans], device=device)
    return q, qm, a, am


def coconut_loss(model, q, qm, a, am, n_latent):
    """Feed the last hidden state back as the next input embedding, n_latent times."""
    body, emb = model.transformer, model.transformer.wte
    ones = qm.new_ones(qm.shape[0], n_latent)
    mask = torch.cat([qm, ones, am], 1)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    end = q.shape[1]
    out = body(inputs_embeds=emb(q), attention_mask=mask[:, :end],
               position_ids=pos[:, :end], use_cache=True)
    for _ in range(n_latent):
        thought = out.last_hidden_state[:, -1:, :]
        out = body(inputs_embeds=thought, attention_mask=mask[:, :end + 1],
                   position_ids=pos[:, end:end + 1], past_key_values=out.past_key_values,
                   use_cache=True)
        end += 1
    out = body(inputs_embeds=emb(a), attention_mask=mask, position_ids=pos[:, end:],
               past_key_values=out.past_key_values, use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, :-1])
    labels = a[:, 1:].masked_fill(am[:, 1:] == 0, -100)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=990)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=8,
                   help="examples per forward pass; gradients accumulate up to --batch-size")
    p.add_argument("--n-latent", type=int, default=6)
    p.add_argument("--warmup", type=int, default=5, help="steps left out of the timing summary")
    args = p.parse_args()
    assert args.batch_size % args.micro_batch == 0

    assert torch.cuda.is_available(), "no GPU visible"
    device = "cuda"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    tok.add_tokens(["<|start-latent|>", "<|end-latent|>"])
    model.resize_token_embeddings(len(tok))
    start_id, end_id = tok.convert_tokens_to_ids(["<|start-latent|>", "<|end-latent|>"])
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    with open(args.data) as f:
        rows = json.load(f)
    order = random.sample(range(len(rows)), args.steps * args.batch_size)
    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu={gpu.name} mem={gpu.total_memory / 2**30:.1f}GiB torch={torch.__version__} "
          f"transformers={transformers.__version__} train_rows={len(rows)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    log = []
    for step in range(args.steps):
        idx = order[step * args.batch_size:(step + 1) * args.batch_size]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        value, qlen, n_micro = 0.0, 0, args.batch_size // args.micro_batch
        for m in range(n_micro):
            sub = idx[m * args.micro_batch:(m + 1) * args.micro_batch]
            batch = make_batch([rows[i] for i in sub], tok, start_id, end_id, device)
            loss = coconut_loss(model, *batch, args.n_latent) / n_micro
            loss.backward()
            value += loss.item()
            qlen = max(qlen, batch[0].shape[1])
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert value == value, f"NaN loss at step {step}"
        log.append({"step": step, "loss": value, "sec": dt, "question_len": qlen})
        print(f"step {step:3d} loss {value:.4f} sec {dt:.3f} question_len {qlen}",
              flush=True)

    secs = [r["sec"] for r in log[args.warmup:]]
    summary = {
        "gpu": gpu.name, "gpu_mem_gib": gpu.total_memory / 2**30,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size, "micro_batch": args.micro_batch,
        "n_latent": args.n_latent, "precision": "fp32", "train_rows": len(rows),
        "sec_per_step_mean": statistics.mean(secs), "sec_per_step_median": statistics.median(secs),
        "sec_per_step_max": max(secs),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
    }
    print(json.dumps(summary, indent=1), flush=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "steps": log}, f, indent=1)


if __name__ == "__main__":
    main()
