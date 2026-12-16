"""Metrics of the proposal (section 6) for color-matching rollout logs, as one Markdown row per log:
success (Wilson 95% CI), matching accuracy (right box / blocks in a box), placement rate (blocks in a box / all blocks),
scenes the matcher read completely right, mean time of successful episodes (last block in its box), and the first
failure of every failed episode in the order the blocks are handled.
Usage: python3 notes/act/raw/advanced/proposal_metrics.py outputs/rollout/fix/cm_match_*_s42.jsonl"""
import json, math, sys
from collections import Counter
from pathlib import Path

BLOCKS = ("bridge", "cylinder", "triangle")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d * 100, (c + h) / d * 100


def kind(p, b):
    if p["placed_in"][b] == p["target_bin"][b]:
        return None
    if p["placed_in"][b] is not None:
        return "wrong box"
    return "lifted, not in a box" if (p["lift_m"][b] or 0) > 0.05 else "not lifted"


print("| run | success | 95% CI | matching | placement | matcher all right | mean time (s) | first failure |")
print("|---|---|---|---|---|---|---|---|")
for path in sys.argv[1:]:
    eps = [e for e in map(json.loads, open(path)) if e.get("type") == "episode"]
    n = len(eps)
    ok = [e for e in eps if e["status"] == "succeeded"]
    placed = right = 0
    times, fails = [], Counter()
    for e in eps:
        p = e["progress"]
        placed += sum(p["placed_in"][b] is not None for b in BLOCKS)
        right += sum(p["placed_in"][b] is not None and p["placed_in"][b] == p["target_bin"][b] for b in BLOCKS)
        if e["status"] == "succeeded":
            times.append(max(p["first_in_box_s"][b] for b in BLOCKS))
        else:
            first = next(((b, k) for b in BLOCKS if (k := kind(p, b))), None)
            fails[f"{first[0]} {first[1]}" if first else "all in their box, not counted as success"] += 1
    read = [all(e["progress"]["matcher_target_right"]) for e in eps if "matcher_target_right" in e["progress"]]
    lo, hi = wilson(len(ok), n)
    print(f"| {Path(path).stem} | {len(ok)}/{n} | {lo:.1f}-{hi:.1f}% | {right}/{placed} ({right / max(placed, 1) * 100:.0f}%) |"
          f" {placed}/{3 * n} ({placed / (3 * n) * 100:.0f}%) | {f'{sum(read)}/{len(read)}' if read else '-'} |"
          f" {sum(times) / len(times) if times else float('nan'):.1f} | {', '.join(f'{k} {v}' for k, v in fails.most_common()) or '-'} |")
