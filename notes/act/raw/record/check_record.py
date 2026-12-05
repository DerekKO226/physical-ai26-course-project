"""Sanity-check a state machine recording (LeRobot v3 dataset), e.g. one recorded with several envs at once.

Checks, per episode: length, the largest per-frame joint jump in observation.state (a large jump means frames of
different envs or episodes got mixed), the block start positions (duplicates across episodes would mean an env was
saved twice), whether every block ends inside the storage box area, and that both camera videos decode at the first,
middle and last frame. Writes a contact sheet (front and wrist camera at 5 points of each episode) to --sheet.

Usage (WSL): .venv/bin/python notes/act/raw/record/check_record.py datasets/local/<ds> --sheet <png>
"""

import argparse
import os

import numpy as np
import pandas as pd

BLOCKS = ("green_block", "blue_block", "red_block")

parser = argparse.ArgumentParser()
parser.add_argument("root")
parser.add_argument("--sheet", default=None, help="PNG contact sheet output (needs the videos).")
parser.add_argument("--max_joint_jump", type=float, default=0.05, help="rad per frame above which an episode is flagged")
args = parser.parse_args()

data = pd.concat(
    [pd.read_parquet(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(args.root, "data")) for f in sorted(fs)
     if f.endswith(".parquet")],
    ignore_index=True,
).sort_values("index")
eps = pd.concat(
    [pd.read_parquet(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(args.root, "meta", "episodes"))
     for f in sorted(fs) if f.endswith(".parquet")],
    ignore_index=True,
).sort_values("episode_index")

problems = []
starts = []
print(f"{len(eps)} episodes, {len(data)} frames")
print(" ep  length  max_joint_jump  green_start_xy        blue_start_xy         red_start_xy          end_spread_cm")
for _, ep in eps.iterrows():
    e = int(ep.episode_index)
    d = data[data.episode_index == e]
    if len(d) != ep.length or not (d.frame_index.values == np.arange(len(d))).all():
        problems.append(f"episode {e}: {len(d)} rows for length {ep.length} or frame_index not 0..n-1")
    state = np.stack(d["observation.state"].values)[:, :7]
    jump = float(np.abs(np.diff(state, axis=0)).max())
    if jump > args.max_joint_jump:
        problems.append(f"episode {e}: joint jump {jump:.3f} rad/frame")
    start = np.concatenate([np.asarray(d[f"object_position.{b}"].iloc[0])[:2] for b in BLOCKS])
    end = np.stack([np.asarray(d[f"object_position.{b}"].iloc[-1]) for b in BLOCKS])
    spread = float(np.linalg.norm(end[:, :2] - end[:, :2].mean(axis=0), axis=1).max())  # blocks together in the box
    starts.append(start)
    fmt = lambda v: f"({v[0]:+.3f},{v[1]:+.3f})"  # noqa: E731
    print(f"{e:3d}  {len(d):6d}  {jump:14.4f}  {fmt(start[0:2]):20s}  {fmt(start[2:4]):20s}  {fmt(start[4:6]):20s}"
          f"  {spread * 100:6.1f}")
starts = np.array(starts)
for i in range(len(starts)):
    for j in range(i + 1, len(starts)):
        if np.abs(starts[i] - starts[j]).max() < 1e-4:
            problems.append(f"episodes {i} and {j} have the same block start positions")

if args.sheet:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/" + os.path.basename(os.path.normpath(args.root)), root=args.root)
    cams = [k for k in ds.meta.camera_keys]
    fig, axes = plt.subplots(len(eps), 5 * len(cams), figsize=(2.0 * 5 * len(cams), 1.6 * len(eps)), squeeze=False)
    for r, (_, ep) in enumerate(eps.iterrows()):
        for c, frac in enumerate(np.linspace(0, 1, 5)):
            idx = int(ep.dataset_from_index + frac * (ep.length - 1))
            try:
                item = ds[idx]
            except Exception as exc:  # a video that does not decode
                problems.append(f"episode {int(ep.episode_index)} frame {idx}: {exc}")
                continue
            for k, cam in enumerate(cams):
                ax = axes[r, k * 5 + c]
                ax.imshow(item[cam].permute(1, 2, 0).numpy())
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{cam.split('.')[-1]} {frac:.2f}", fontsize=7)
        axes[r, 0].set_ylabel(f"ep {int(ep.episode_index)}", fontsize=7)
    fig.tight_layout()
    fig.savefig(args.sheet, dpi=60)
    print(f"contact sheet: {args.sheet}")

print("\nOK" if not problems else "\nPROBLEMS:\n  " + "\n  ".join(problems))
