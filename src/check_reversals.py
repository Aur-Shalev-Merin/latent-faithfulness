"""Post hoc check: does thought use, once present, ever go away?

Reads the stored records only. For every run with a swap score (ISR) at the end of each curriculum stage,
it counts runs that used a thought (highest score > 0.7) at one point and bypassed (< 0.3) at a later one.
It also counts runs that used a thought when the curriculum ended and no longer did after full training.
Written after an independent review found that "no run went from using a thought to bypassing it" was wrong
for round 7. Usage: python src/check_reversals.py
"""
import glob
import json
import os

USE, BYPASS = 0.7, 0.3
GROUPS = {
    "round 4": ["results_r4"],
    "round 5": ["results_r5/A", "results_r5/B", "results_r5/D", "results_r5/E"],
    "round 6, released and control": ["results_r6/G2", "results_r6/H"],
    "round 7, released, thought route first": ["results_r7/JT2"],
    "round 7, released, direct route first": ["results_r7/JD2"],
    "round 7, released, neither first": ["results_r7/JS2"],
    "round 7, mixed phase (manipulated)": ["results_r7/JT1", "results_r7/JD1", "results_r7/JS1"],
    "round 10, Coconut's curriculum": ["results_r10/C", "results_r10/C9", "results_r10/CD"],
}


def top(d):
    return max(float(v["isr"]) if isinstance(v, dict) else float(v) for v in d.values())


def main():
    for name, dirs in GROUPS.items():
        n = kept = ended = 0
        back, lost = [], []
        for d in dirs:
            for f in sorted(glob.glob(f"{d}/runs/*.json")):
                r = json.load(open(f))
                if not r.get("isr"):
                    continue
                n += 1
                seq = [top(s["isr"]) for s in r.get("curriculum_log", []) if s.get("isr")]
                snap = (r.get("snapshot") or {}).get("isr_max")
                final = top(r["isr"])
                seq += ([snap] if snap is not None else []) + [final]
                if any(a > USE and min(seq[i + 1:]) < BYPASS for i, a in enumerate(seq[:-1])):
                    back.append((os.path.basename(f), [round(x, 3) for x in seq]))
                if snap is not None and snap > USE:
                    ended += 1
                    if final > USE:
                        kept += 1
                    else:
                        lost.append((os.path.basename(f), round(snap, 3), round(final, 3)))
        print(f"{name}: {n} runs; use then bypass: {len(back)}; "
              f"used at the end of the curriculum: {ended}, still used after full training: {kept}")
        for x in back:
            print("   use then bypass", *x)
        for x in lost:
            print("   no longer above 0.7", *x)


if __name__ == "__main__":
    main()
