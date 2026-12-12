"""Copy a Toy Blocks Color Sorting dataset with the target bin of every block appended to observation.state (P2).

ACT reads no task text. This gives it the assignment the instruction implies: for each block (bridge, cylinder,
triangle) a one-hot over the bins (bin_1, bin_2, bin_3) of the bin with the block's color, 9 values appended to the 9
joint positions (names ``target.<block>.<bin>``). The values come from the recorded ``object_color.*`` columns, so
nothing is re-recorded. rollout.py feeds the same values from ``env.sorting_target_bin`` with
``--state_sorting_target``.

The copy hard-links the videos and the other files; the data parquet files, meta/info.json, meta/stats.json and the
per-episode stats in meta/episodes are written anew (os.replace, so the source files stay as they are).

Usage (WSL, repo root): .venv/bin/python scripts/advanced/add_sorting_target_state.py datasets/local/<src> datasets/local/<dst>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
TARGET_NAMES = [f"target.{block}.{b}" for block in BLOCKS for b in BINS]
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def target_onehot(frame_colors: dict[str, np.ndarray]) -> np.ndarray:
    """``(n, 9)`` float32 from ``{object: (n, 3) colors}``: one-hot of the bin with each block's color."""
    n = len(next(iter(frame_colors.values())))
    out = np.zeros((n, len(BLOCKS), len(BINS)), np.float32)
    bins = np.stack([frame_colors[b] for b in BINS], axis=1)  # (n, 3 bins, 3 rgb)
    for i, block in enumerate(BLOCKS):
        dist = np.abs(bins - frame_colors[block][:, None, :]).max(axis=2)  # (n, 3 bins)
        k = dist.argmin(axis=1)
        if not np.all(dist[np.arange(n), k] < 1e-4):
            raise ValueError(f"{block}: no bin has exactly its color in some frames")
        out[np.arange(n), i, k] = 1.0
    return out.reshape(n, -1)


def stats_of(x: np.ndarray) -> dict[str, list]:
    s = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    s.update({k: np.quantile(x, q, axis=0) for k, q in QUANTILES.items()})
    return {k: np.asarray(v, dtype=np.float64).tolist() for k, v in s.items()}


def replace_file(path: str, write) -> None:
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)  # new inode: the hard-linked source keeps its content


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists")
    subprocess.run(["cp", "-al", a.src, a.dst], check=True)

    extra_all = []
    per_episode: dict[int, np.ndarray] = {}
    for f in sorted(glob.glob(os.path.join(a.dst, "data", "**", "*.parquet"), recursive=True)):
        d = pd.read_parquet(f)
        colors = {k: np.stack(d[f"object_color.{k}"].values).astype(np.float32) for k in BLOCKS + BINS}
        extra = target_onehot(colors)
        state = np.stack(d["observation.state"].values).astype(np.float32)
        d["observation.state"] = list(np.concatenate([state, extra], axis=1))
        replace_file(f, lambda p, d=d: d.to_parquet(p, index=False))
        extra_all.append(extra)
        for e in np.unique(d.episode_index.values):
            rows = extra[d.episode_index.values == e]
            if not np.all(rows == rows[0]):
                raise ValueError(f"episode {e}: target bins change within the episode")
            per_episode[int(e)] = rows[0]
        print(f"{f}: {len(d)} frames", flush=True)
    extra_all = np.concatenate(extra_all)

    info_path = os.path.join(a.dst, "meta", "info.json")
    info = json.load(open(info_path))
    feat = info["features"]["observation.state"]
    feat["shape"] = [feat["shape"][0] + len(TARGET_NAMES)]
    feat["names"] = list(feat["names"]) + TARGET_NAMES
    replace_file(info_path, lambda p: json.dump(info, open(p, "w"), indent=4))

    stats_path = os.path.join(a.dst, "meta", "stats.json")
    stats = json.load(open(stats_path))
    new = stats_of(extra_all)
    for k, v in new.items():
        stats["observation.state"][k] = list(stats["observation.state"][k]) + v
    replace_file(stats_path, lambda p: json.dump(stats, open(p, "w"), indent=4))

    for f in sorted(glob.glob(os.path.join(a.dst, "meta", "episodes", "**", "*.parquet"), recursive=True)):
        d = pd.read_parquet(f)
        for k in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99"):
            col = f"stats/observation.state/{k}"
            d[col] = [np.concatenate([np.asarray(v), per_episode[int(e)]]) for v, e in zip(d[col], d.episode_index)]
        col = "stats/observation.state/std"
        d[col] = [np.concatenate([np.asarray(v), np.zeros(len(TARGET_NAMES))]) for v in d[col]]
        replace_file(f, lambda p, d=d: d.to_parquet(p, index=False))
    print(f"wrote {a.dst}: observation.state {feat['shape']}, target mean {np.round(extra_all.mean(0), 3).tolist()}")


if __name__ == "__main__":
    main()
