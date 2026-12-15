"""Counterfactual color sorting rollouts (eval/toy_blocks_color_sorting_counterfactual_eval.py): episodes 3s..3s+2
share scene s and differ only in the bin colors, so each block's answer is each bin once.

Per block over the scenes: does the destination follow the colors?
  all 3 right    : right bin in all three episodes of the scene (follows the colors)
  same bin x3    : same bin in all three (goes by position, at most 1 of 3 right)
  3 distinct bins: moves with the bins but not necessarily right
Chance reference if the destination were independent of the colors: P(all 3 right) = 1/27 per block, given a
uniform choice; a fixed bin gives exactly 1 right of 3.
Usage: python3 counterfactual_breakdown.py <rollout.jsonl> [...]"""
import json, sys
from collections import Counter, defaultdict

BLOCKS = ("bridge", "cylinder", "triangle")
for path in sys.argv[1:]:
    eps = {e["episode"]: e for e in map(json.loads, open(path)) if e.get("type") == "episode"}
    scenes = defaultdict(dict)
    for i, e in eps.items():
        scenes[i // 3][i % 3] = e
    full = {s: v for s, v in scenes.items() if len(v) == 3}
    def same_scene(v):  # positions within 1 mm (logged float32 noise is ~1e-6 m), identical lighting
        a = v[0]["factors"]
        return all(max(abs(x - y) for b in a["object_position"] for x, y in zip(a["object_position"][b], e["factors"]["object_position"][b])) < 1e-3
                   and e["factors"]["lighting"] == a["lighting"] for e in v.values())
    bad = [s for s, v in full.items() if not same_scene(v)]
    succ = sum(e["status"] == "succeeded" for e in eps.values())
    print(f"=== {path}: {len(eps)} episodes, {len(full)} full scenes, success {succ}/{len(eps)}"
          + (f"; WARNING scenes with differing positions: {bad}" if bad else ""))
    for b in BLOCKS:
        c = Counter(); right = 0
        for v in full.values():
            placed = [v[k]["progress"]["placed_in"][b] for k in range(3)]
            target = [v[k]["progress"]["target_bin"][b] for k in range(3)]
            if len(set(target)) != 3:
                c["answers not rotated (check setup)"] += 1
            r = sum(p == t for p, t in zip(placed, target)); right += r
            if r == 3: c["all 3 right"] += 1
            elif None not in placed and len(set(placed)) == 1: c["same bin x3"] += 1
            elif None not in placed and len(set(placed)) == 3: c["3 distinct bins, not all right"] += 1
            else: c["other"] += 1
        n = len(full)
        print(f"  {b:9s} right {right}/{3 * n}  " + ", ".join(f"{k} {v}/{n}" for k, v in c.most_common()))
    allright = sum(all(v[k]["status"] == "succeeded" for k in range(3)) for v in full.values())
    print(f"  scenes with all 3 episodes succeeded: {allright}/{len(full)}")
