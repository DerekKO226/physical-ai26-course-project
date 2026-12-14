"""Key frames of a paired Toy Blocks Color Sorting recording (layout_repeats = 3), to check by eye.

Episodes are grouped by block start positions as in check_sorting.py --paired. For each chosen layout one JPG is
written with one row per episode of the layout and the front camera at: the first frame, the frame each block is
first over its final bin (in the order it is moved) plus --after frames, and the last frame. Each row is labeled
with the episode index, the bin colors (bin_1 bin_2 bin_3) and each block's color and target bin.

What should be the same within a layout: block start positions, light. What should differ: the bin colors, so that
each block goes to a different bin in each of the 3 episodes.

Usage (WSL, repo root):
    .venv/bin/python notes/act/raw/advanced/paired_keyframes.py datasets/local/<ds> --out notes/act/raw/advanced/csp_test
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument("root")
parser.add_argument("--out", required=True, help="output prefix; writes <out>_layout<k>.jpg")
parser.add_argument("--layouts", type=str, default="0,1", help="comma-separated layout indices (in recording order)")
parser.add_argument("--after", type=int, default=40, help="frames after the block is first over its bin")
parser.add_argument("--cam", type=str, default="observation.images.front")
parser.add_argument("--scale", type=float, default=0.5)
args = parser.parse_args()

PALETTE = {
    "red": (0.75, 0.04, 0.04), "yellow": (0.85, 0.65, 0.02), "green": (0.05, 0.50, 0.06),
    "cyan": (0.02, 0.55, 0.60), "blue": (0.04, 0.12, 0.80), "purple": (0.42, 0.06, 0.62),
}
BLOCKS = ("bridge", "cylinder", "triangle")
BINS = {"bin_1": (3.02, 0.67), "bin_2": (3.02, 0.83), "bin_3": (3.02, 0.99)}
BIN_HALF = 0.054


def read(sub):
    files = sorted(glob.glob(os.path.join(args.root, sub, "**", "*.parquet"), recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def color_name(v):
    return min(PALETTE, key=lambda k: np.abs(np.array(PALETTE[k]) - v).max())


data = read("data").sort_values("index")
eps = read("meta/episodes").sort_values("episode_index")
info = []  # per episode: index, start positions, colors, frames to show
for _, ep in eps.iterrows():
    e = int(ep.episode_index)
    d = data[data.episode_index == e]
    colors = {o: color_name(np.asarray(d[f"object_color.{o}"].iloc[0])) for o in BLOCKS + tuple(BINS)}
    placed = []
    for b in BLOCKS:
        pos = np.stack(d[f"object_position.{b}"].values)
        end = pos[-1]
        k = next(k for k, (x, y) in BINS.items() if abs(end[0] - x) < BIN_HALF and abs(end[1] - y) < BIN_HALF)
        x, y = BINS[k]
        over = np.where((np.abs(pos[:, 0] - x) < BIN_HALF) & (np.abs(pos[:, 1] - y) < BIN_HALF))[0]
        placed.append((int(over[0]), b, k))
    placed.sort()
    frames = [0] + [min(f + args.after, len(d) - 1) for f, _, _ in placed] + [len(d) - 1]
    start = np.concatenate([np.asarray(d[f"object_position.{b}"].iloc[0])[:2] for b in BLOCKS])
    info.append(dict(e=e, start=start, colors=colors, placed=placed, frames=frames,
                     base=int(ep.dataset_from_index)))

groups = []
for i, it in enumerate(info):
    for g in groups:
        if np.abs(info[g[0]]["start"] - it["start"]).max() < 1e-4:
            g.append(i)
            break
    else:
        groups.append([i])
print(f"{len(groups)} layouts; episodes per layout: {[[info[i]['e'] for i in g] for g in groups]}")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ds = LeRobotDataset("local/" + os.path.basename(os.path.normpath(args.root)), root=args.root)


def frame(idx):
    t = ds[idx][args.cam]  # C,H,W float 0-1
    img = Image.fromarray((t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8))
    return img.resize((int(img.width * args.scale), int(img.height * args.scale)))


for li in [int(s) for s in args.layouts.split(",")]:
    if li >= len(groups):
        print(f"layout {li}: not recorded")
        continue
    rows = []
    for i in groups[li]:
        it = info[i]
        imgs = [frame(it["base"] + f) for f in it["frames"]]
        w, h = imgs[0].size
        label_h = 34
        row = Image.new("RGB", (w * len(imgs), h + label_h), "white")
        for c, im in enumerate(imgs):
            row.paste(im, (c * w, label_h))
        draw = ImageDraw.Draw(row)
        cols = it["colors"]
        line1 = f"ep {it['e']}  bins: " + "  ".join(f"{k}={cols[k]}" for k in BINS)
        line2 = "order: " + ", ".join(f"{cols[b]} {b} -> {k}" for _, b, k in it["placed"])
        line2 += "   | frames " + " ".join(str(f) for f in it["frames"])
        draw.text((4, 2), line1, fill="black")
        draw.text((4, 17), line2, fill="black")
        rows.append(row)
        print(f"layout {li} {line1} | {line2}")
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    path = f"{args.out}_layout{li}.jpg"
    sheet.save(path, quality=85)
    print("wrote", path, sheet.size)
