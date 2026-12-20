"""Side-by-side training-loss curves of two timing runs, and their largest per-step gap.

Usage: python alpine/compare_runs.py A.json B.json [--label-a fp32 --label-b bf16] [--from-step N]
Reads only the per-step loss and time that alpine/coconut_timing.py logs.
"""
import argparse
import json


def load(path):
    with open(path) as f:
        d = json.load(f)
    return {r["step"]: r for r in d["steps"]}, d["summary"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--from-step", type=int, default=0)
    args = p.parse_args()
    a, sa = load(args.a)
    b, sb = load(args.b)
    steps = sorted(s for s in set(a) & set(b) if s >= args.from_step)
    print(f"{'step':>4} {args.label_a:>10} {args.label_b:>10} {'diff':>10}")
    gaps = []
    for s in steps:
        d = b[s]["loss"] - a[s]["loss"]
        gaps.append((abs(d), s))
        print(f"{s:4d} {a[s]['loss']:10.4f} {b[s]['loss']:10.4f} {d:+10.4f}")
    g, s = max(gaps)
    print(f"largest |gap| = {g:.4f} at step {s}; mean |gap| = {sum(x for x, _ in gaps) / len(gaps):.4f} "
          f"over {len(gaps)} steps")
    for lab, sm in ((args.label_a, sa), (args.label_b, sb)):
        print(f"{lab}: sec/step mean {sm['sec_per_step_mean']}, peak alloc {sm['peak_allocated_gib']:.2f} GiB, "
              f"peak reserved {sm['peak_reserved_gib']:.2f} GiB, swap pass {sm.get('swap_timing_sec')}")


if __name__ == "__main__":
    main()
