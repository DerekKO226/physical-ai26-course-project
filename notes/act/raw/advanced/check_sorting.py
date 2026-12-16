"""Sanity-check a Toy Blocks Color Sorting recording (LeRobot v3 dataset). Last line is "OK" when nothing is wrong.

Per episode: rows / frame_index, largest per-frame arm joint jump, colors constant over the episode and one of the six
palette colors, the bins hold the same three colors as the blocks, the color set is a training set (not held out), the
task text names each block's color, every block ends inside the bin of its own color, the longest static stretch of the
arm (entry lesson: long holds in demos made the policy stall, experiment_log 10.15-10.16). Across episodes: duplicate
block start positions, how many of the 16 training color sets the first 75 / 150 / all episodes cover. Decodes both
videos at the first and last frame of a few episodes.

--paired (layout_repeats = 3 recordings): same start positions are expected instead of flagged. Episodes are grouped
by start positions; within a group the light must be the same and no block may go to the same bin twice (a full group
of 3 sends each block to each bin once). Group sizes are reported (fewer than 3 when a demo was dropped or at the end).

Usage (WSL, repo root): .venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/<ds> [--paired]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

PALETTE = {
    "red": (0.75, 0.04, 0.04), "yellow": (0.85, 0.65, 0.02), "green": (0.05, 0.50, 0.06),
    "cyan": (0.02, 0.55, 0.60), "blue": (0.04, 0.12, 0.80), "purple": (0.42, 0.06, 0.62),
}
HELDOUT = [{"red", "yellow", "cyan"}, {"red", "blue", "purple"}, {"yellow", "green", "purple"}, {"green", "cyan", "blue"}]
BLOCKS = ("bridge", "cylinder", "triangle")
BINS = {"bin_1": (3.02, 0.67), "bin_2": (3.02, 0.83), "bin_3": (3.02, 0.99)}
BIN_HALF = 0.054  # success region half width (sorting.py)

parser = argparse.ArgumentParser()
parser.add_argument("root")
parser.add_argument("--max_joint_jump", type=float, default=0.05)
parser.add_argument("--max_hold", type=int, default=30, help="frames; longer static arm stretches are flagged")
parser.add_argument("--paired", action="store_true", help="paired layouts (layout_repeats = 3), see the docstring")
parser.add_argument("--matching", action="store_true", help="Toy Blocks Color Matching (group proposal setting)")
args = parser.parse_args()
BIN_HALF_XY = (BIN_HALF, BIN_HALF)
if args.matching:
    del PALETTE["cyan"]
    HELDOUT = []
    BINS = {"bin_1": (3.47, 0.70), "bin_2": (3.30, 0.70), "bin_3": (3.13, 0.70)}
    BIN_HALF_XY = (0.055, 0.085)


def read(sub):
    files = sorted(glob.glob(os.path.join(args.root, sub, "**", "*.parquet"), recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def color_name(v):
    name = min(PALETTE, key=lambda k: np.abs(np.array(PALETTE[k]) - v).max())
    return name if np.abs(np.array(PALETTE[name]) - v).max() < 0.02 else None


def longest_hold(s, thr=0.003):
    best, i = 0, 0
    while i < len(s):
        j = i + 1
        while j < len(s) and np.abs(s[j] - s[i]).max() < thr:
            j += 1
        best, i = max(best, j - i), j
    return best


data = read("data").sort_values("index")
eps = read("meta/episodes").sort_values("episode_index")
problems, starts, sets, holds, lengths, lights, targets, cases = [], [], [], [], [], [], [], []
for _, ep in eps.iterrows():
    e = int(ep.episode_index)
    d = data[data.episode_index == e]
    lengths.append(len(d))
    if len(d) != ep.length or not (d.frame_index.values == np.arange(len(d))).all():
        problems.append(f"ep {e}: {len(d)} rows for length {ep.length} or frame_index not 0..n-1")
    arm = np.stack(d["observation.state"].values)[:, :7]
    jump = float(np.abs(np.diff(arm, axis=0)).max())
    if jump > args.max_joint_jump:
        problems.append(f"ep {e}: joint jump {jump:.3f} rad/frame")
    holds.append(longest_hold(arm))
    if holds[-1] > args.max_hold:
        problems.append(f"ep {e}: arm static for {holds[-1]} frames")
    colors = {}
    for obj in BLOCKS + tuple(BINS):
        c = np.stack(d[f"object_color.{obj}"].values)
        if not np.allclose(c, c[0]):
            problems.append(f"ep {e}: {obj} color changes within the episode")
        colors[obj] = color_name(c[0])
        if colors[obj] is None:
            problems.append(f"ep {e}: {obj} color {np.round(c[0], 3)} not in the palette")
    block_set = {colors[b] for b in BLOCKS}
    if len(block_set) != 3 or block_set != {colors[b] for b in BINS}:
        problems.append(f"ep {e}: block colors {block_set} vs bin colors {[colors[b] for b in BINS]}")
    if block_set in HELDOUT:
        problems.append(f"ep {e}: held-out color set {sorted(block_set)}")
    sets.append(frozenset(block_set))
    task = ep.tasks[0]
    for b in BLOCKS:
        if args.matching:
            if task != "pick up each block and place it into the box of the same color.":
                problems.append(f"ep {e}: task text {task!r}")
        elif f"the {colors[b]} {b} into the {colors[b]} bin" not in task:
            problems.append(f"ep {e}: task text does not match {colors[b]} {b}: {task!r}")
        end = np.asarray(d[f"object_position.{b}"].iloc[-1])
        inside = [k for k, (x, y) in BINS.items() if abs(end[0] - x) < BIN_HALF_XY[0] and abs(end[1] - y) < BIN_HALF_XY[1]]
        if len(inside) != 1 or colors[inside[0]] != colors[b]:
            problems.append(f"ep {e}: {colors[b]} {b} ended at {np.round(end, 3)} (bins {inside})")
    starts.append(np.concatenate([np.asarray(d[f"object_position.{b}"].iloc[0])[:2] for b in BLOCKS]))
    lights.append(np.asarray(d["lighting.rect_light"].iloc[0], dtype=float))
    bin_of = {colors[k]: i for i, k in enumerate(BINS)}
    targets.append(tuple(bin_of.get(colors[b], -1) for b in BLOCKS))
    cases.append(tuple(colors[b] for b in BLOCKS))

starts = np.array(starts)
groups = []  # lists of episode positions with the same start positions
for i in range(len(starts)):
    for g in groups:
        if np.abs(starts[g[0]] - starts[i]).max() < 1e-4:
            g.append(i)
            break
    else:
        groups.append([i])
if not args.paired:
    for g in groups:
        if len(g) > 1:
            problems.append(f"episodes {g} have the same block start positions")
else:
    sizes = pd.Series([len(g) for g in groups]).value_counts().sort_index()
    print(f"paired: {len(groups)} layouts; layouts by episode count {({int(k): int(v) for k, v in sizes.items()})}")
    for g in groups:
        if len(g) > 3:
            problems.append(f"layout of episodes {g}: {len(g)} episodes (> 3)")
        if any(np.abs(lights[i] - lights[g[0]]).max() > 1e-3 for i in g):
            problems.append(f"layout of episodes {g}: light differs within the layout")
        for b, name in enumerate(BLOCKS):
            bins = [targets[i][b] for i in g]
            if len(set(bins)) != len(bins):
                problems.append(f"layout of episodes {g}: {name} goes to bins {bins} (repeated)")
    per_bin = np.zeros((3, 3), int)
    for t in targets:
        for b in range(3):
            per_bin[b, t[b]] += 1
    print("paired: episodes per (block, target bin):", {name: per_bin[b].tolist() for b, name in enumerate(BLOCKS)})

print(f"{len(eps)} episodes, {len(data)} frames; length min/median/max {min(lengths)}/{int(np.median(lengths))}/{max(lengths)}")
print(f"longest static arm stretch (frames): median {int(np.median(holds))}, max {max(holds)}")
if args.matching:
    per_case = pd.Series([" ".join(c) for c in cases]).value_counts()
    print(f"color-to-shape cases: {len(per_case)} / 60, per case min {per_case.min()} max {per_case.max()}")
    per_bin = {b: np.bincount([t[i] for t in targets], minlength=3).tolist() for i, b in enumerate(BLOCKS)}
    print("episodes per (block, target box):", per_bin)
    xy = np.array(starts).reshape(-1, 3, 2)
    print("start ranges (m):", {b: np.round([xy[:, i].min(0), xy[:, i].max(0)], 3).tolist() for i, b in enumerate(BLOCKS)})
    if len(per_case) < 60 or per_case.min() < 2:
        problems.append("not every color-to-shape case has 2 episodes")
for n in () if args.matching else (75, 150, len(sets)):
    sub = sets[:n]
    counts = pd.Series([" ".join(sorted(s)) for s in sub]).value_counts()
    print(f"first {len(sub)} eps: {len(counts)} / 16 training color sets, per set min {counts.min()} max {counts.max()}")

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/" + os.path.basename(os.path.normpath(args.root)), root=args.root)
    for e in sorted({0, len(eps) // 2, len(eps) - 1}):
        a = int(ds.meta.episodes[e]["dataset_from_index"])
        b = int(ds.meta.episodes[e]["dataset_to_index"]) - 1
        for i in (a, b):
            item = ds[i]
            for cam in ("observation.images.front", "observation.images.wrist"):
                if float(item[cam].float().std()) < 1e-3:
                    problems.append(f"ep {e} frame {i}: {cam} looks blank")
    print("video decode ok at first/last frame of episodes", sorted({0, len(eps) // 2, len(eps) - 1}))
except Exception as exc:  # noqa: BLE001
    problems.append(f"video decode failed: {exc!r}")

for p in problems:
    print("PROBLEM", p)
print("OK" if not problems else f"{len(problems)} problems")
