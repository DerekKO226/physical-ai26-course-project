"""Grid of camera frames at fixed frame indices of chosen episodes (one row per episode).

Used to look at the pre-grasp phases of the v3 / v3b demos (approach end f350, align f350-410, descend, close ~f465).
Usage: .venv/bin/python notes/act/raw/record/wrist_frames.py datasets/local/<ds> --episodes 0 1 2 \
           --frames 340 350 360 370 380 395 410 440 465 --out <jpg> [--camera observation.images.wrist]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("root")
parser.add_argument("--episodes", type=int, nargs="+", required=True)
parser.add_argument("--frames", type=int, nargs="+", required=True)
parser.add_argument("--camera", default="observation.images.wrist")
parser.add_argument("--out", required=True)
args = parser.parse_args()

ds = LeRobotDataset("local/" + os.path.basename(os.path.normpath(args.root)), root=args.root)
fig, axes = plt.subplots(len(args.episodes), len(args.frames),
                         figsize=(2.4 * len(args.frames), 1.9 * len(args.episodes)), squeeze=False)
for r, ep in enumerate(args.episodes):
    start = int(ds.meta.episodes[ep]["dataset_from_index"])
    for c, f in enumerate(args.frames):
        ax = axes[r, c]
        ax.imshow(ds[start + f][args.camera].permute(1, 2, 0).numpy())
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"ep{ep} f{f}", fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=70)
print(args.out)
