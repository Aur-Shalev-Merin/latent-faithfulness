"""GPU-hour estimate for one Coconut run on ProsQA from the full-A100 bf16 stage timings.

Schedule from the ProsQA config of github.com/facebookresearch/coconut: 50 epochs, 5 epochs per
stage, stages 0-5 for epochs 0-29, stage 6 (all steps latent in ProsQA) for epochs 30-49, effective
batch 128. Training steps only: per-epoch validation is estimated separately from the swap-pass
timing (500 pairs = 1000 latent forward passes + 500 x 16 decoding steps).
"""
import json

rows = {}
for s in range(7):
    d = json.load(open(f"alpine/logs/full_stage{s}.json"))["summary"]
    rows[s] = d
spe = rows[6]["steps_per_epoch"]
epochs = {s: 5 for s in range(6)}
epochs[6] = 20
total_h = 0.0
print(f"steps per epoch at batch 128: {spe}")
print(f"{'stage':>5} {'epochs':>6} {'sec/step':>9} {'peak GiB':>9} {'hours':>7}")
for s in range(7):
    t = rows[s]["sec_per_step_median"]
    h = epochs[s] * spe * t / 3600
    total_h += h
    print(f"{s:5d} {epochs[s]:6d} {t:9.3f} {rows[s]['peak_allocated_gib']:9.2f} {h:7.2f}")
upper = 50 * spe * rows[6]["sec_per_step_median"] / 3600
print(f"training total: {total_h:.2f} GPU-hours (upper bound if every epoch cost stage 6: {upper:.2f})")
sw = rows[6].get("swap_timing_sec")
print(f"swap pass, 500 pairs, bf16 full A100: {sw:.1f} s")
out = {"steps_per_epoch": spe, "epochs_per_stage": epochs,
       "sec_per_step_median": {s: rows[s]["sec_per_step_median"] for s in rows},
       "training_gpu_hours": total_h, "upper_bound_gpu_hours": upper, "swap_pass_500_sec": sw,
       "gpu": rows[6]["gpu"]}
json.dump(out, open("alpine/logs/gpu_hour_estimate.json", "w"), indent=1)
for name in ("nothought", "random_init"):
    d = json.load(open(f"alpine/logs/full_{name}.json"))
    sm = d["summary"]
    print(f"{name}: sec/step median {sm['sec_per_step_median']:.3f}, peak {sm['peak_allocated_gib']:.2f} GiB, "
          f"loss {d['steps'][0]['loss']:.3f} -> {d['steps'][-1]['loss']:.3f}")
