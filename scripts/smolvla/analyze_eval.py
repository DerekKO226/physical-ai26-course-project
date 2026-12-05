"""Failure analysis of one evaluation run.

usage: python scripts/smolvla/analyze_eval.py <rollout log>
       (a log of scripts/rollout.py run with ROLLOUT_DIAG=1, and the rollout jsonl it names)

Per block: in the box (same ranges as toys_in_box), dropped near the box, moved elsewhere
(dropped or pushed on the way), or not moved. Summarised per episode and per instruction form.
"""

import collections
import json
import math
import os
import re
import sys

log_path = sys.argv[1]
name = os.path.splitext(os.path.basename(log_path))[0]
log = open(log_path, errors="replace").read()
project = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
jsonls = re.findall(r"per-episode log: (\S+\.jsonl)", log)

episodes = {}
for path in jsonls:
    full = os.path.join(project, path)
    if not os.path.exists(full):
        continue
    for line in open(full):
        row = json.loads(line)
        if row["type"] == "header":
            box = row["fixed_objects"]["storage_box"]
        elif row["type"] == "episode":
            episodes[row["episode"]] = row
final = {int(m.group(1)): json.loads(m.group(2)) for m in re.finditer(r"\[Diag\] episode (\d+) \w+ final_pos=(\{.*\})", log)}

BLOCKS = ("green_block", "blue_block", "red_block")
X_RANGE, Y_RANGE, Z_RANGE = (-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)
NEAR = 0.08  # metres outside the box footprint still counted as "near the box"


def box_frame(p):
    """World offset from the box root rotated into the box frame (box yaw from its quaternion)."""
    w, _, _, z = box["rot"]
    yaw = 2 * math.atan2(z, w)
    dx, dy, dz = p[0] - box["pos"][0], p[1] - box["pos"][1], p[2] - box["pos"][2]
    return (dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw), dz)


def classify(start, end):
    bx, by, bz = box_frame(end)
    if X_RANGE[0] < bx < X_RANGE[1] and Y_RANGE[0] < by < Y_RANGE[1] and Z_RANGE[0] < bz < Z_RANGE[1]:
        return "in_box"
    if X_RANGE[0] - NEAR < bx < X_RANGE[1] + NEAR and Y_RANGE[0] - NEAR < by < Y_RANGE[1] + NEAR:
        return "near_box"
    if math.dist(start[:2], end[:2]) > 0.02:
        return "moved"
    return "untouched"


LABEL = {"in_box": "in box", "near_box": "dropped by box", "moved": "dropped/pushed en route", "untouched": "not moved"}
block_stats = collections.Counter()
episode_types = collections.Counter()
by_form = collections.defaultdict(lambda: [0, 0])
blocks_in_box = []
lines = []
for ep in sorted(final):
    row = episodes.get(ep)
    if row is None:
        continue
    form = "name" if "bridge" in row["instruction"] else "color"
    ok = row["status"] == "succeeded"
    by_form[form][0] += ok
    by_form[form][1] += 1
    kinds = {b: classify(row["factors"]["object_position"][b], final[ep][b]) for b in BLOCKS}
    for b, k in kinds.items():
        block_stats[(b, k)] += 1
    n_in = sum(k == "in_box" for k in kinds.values())
    blocks_in_box.append(3 if ok else n_in)
    if ok:
        etype = "success"
    elif all(k == "untouched" for k in kinds.values()):
        etype = "nothing moved"
    elif n_in == 0 and not any(k == "near_box" for k in kinds.values()):
        etype = "touched but none carried to box"
    else:
        etype = f"partial ({n_in}/3 in box)"
    episode_types[etype] += 1
    detail = " ".join(f"{b.split('_')[0]}:{LABEL[k]}" for b, k in kinds.items())
    lines.append(f"  ep{ep:2d} {form:5s} {etype:32s} {detail}")

n = len(lines)
print(f"== {name}: {sum(v[0] for v in by_form.values())}/{n} succeeded")
if blocks_in_box:
    m = sum(blocks_in_box) / len(blocks_in_box)
    sd = (sum((b - m) ** 2 for b in blocks_in_box) / max(len(blocks_in_box) - 1, 1)) ** 0.5
    print(f"mean blocks in box: {m:.2f} / 3 (sd {sd:.2f}, se {sd / len(blocks_in_box) ** 0.5:.2f}, n {len(blocks_in_box)})")
print("by instruction form: " + ", ".join(f"{f} {s}/{t}" for f, (s, t) in sorted(by_form.items())))
print("episode outcome: " + ", ".join(f"{k} {v}" for k, v in episode_types.most_common()))
for b in BLOCKS:
    print(f"  {b:11s} " + ", ".join(f"{LABEL[k]} {block_stats[(b, k)]}" for k in LABEL if block_stats[(b, k)]))
print("\n".join(lines))
