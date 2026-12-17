"""Does the policy fall back to one block per box on same-color scenes? Per color-matching rollout log: episodes whose
blocks ended in different boxes, and right boxes split by whether the block shares its target box with another block.
Usage: python3 one_per_box.py LOG.jsonl [...]"""
import json, sys
from collections import defaultdict
B = ("bridge", "cylinder", "triangle")
for path in sys.argv[1:]:
    E = [e["progress"] for e in map(json.loads, open(path)) if e.get("type") == "episode"]
    placed = [[q["placed_in"][b] for b in B] for q in E]
    full = [p for p in placed if None not in p]
    print(path, f"all three placed {len(full)}/{len(E)}; three different boxes {sum(len(set(p)) == 3 for p in full)}/{len(full)}")
    s = defaultdict(lambda: [0, 0])
    for q, p in zip(E, placed):
        t = [q["target_bin"][b] for b in B]
        for i, b in enumerate(B):
            for k in ("shares its box" if t.count(t[i]) > 1 else "own box", b + (" shared" if t.count(t[i]) > 1 else " own")):
                s[k][0] += p[i] == t[i]; s[k][1] += 1
    print("  right: " + ", ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(s.items())))
    # wrong block that shares its target: does it take a box no other block is meant for?
    free = sum(1 for q, p in zip(E, placed) for i in range(3) if p[i] and p[i] != q["target_bin"][B[i]] and p[i] not in q["target_bin"].values())
    wrong = sum(1 for q, p in zip(E, placed) for i in range(3) if p[i] and p[i] != q["target_bin"][B[i]])
    print(f"  wrong boxes: {free}/{wrong} are a box that no block belongs to")
