"""Train ACT on Toy Blocks Color Sorting with the color-permutation augmentation (scripts/advanced/color_permute.py).

Every training sample gets its own random bijection from the episode's three colors to a training color set
(held-out combinations never appear); the front and wrist images of the sample are recolored with the same
bijection and the actions stay as recorded, because the matching block -> bin does not change. With
``--cperm_keep`` (default 0.2) a sample keeps its original colors. Everything else is plain ``lerobot-train``, so the
run is comparable with act_csp_v1 (same dataset, steps and settings; exp log 12.20).

The augmentation runs in the dataset's ``__getitem__`` (dataloader workers, images in [0, 1] before normalization).
Pass the same ``--cperm_keep`` again on resume: it is not saved.

Usage (WSL, repo root):
    uv run python scripts/advanced/train_act_cperm.py --cperm_keep 0.2 \
        --dataset.repo_id=local/<ds> --dataset.root=datasets/local/<ds> --policy.type=act ... (as lerobot-train)
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import torch

BLOCKS = ("bridge", "cylinder", "triangle")
CAMERAS = ("observation.images.front", "observation.images.wrist")


def load_permuter_module():
    path = Path(__file__).resolve().parent / "color_permute.py"
    spec = importlib.util.spec_from_file_location("color_permute", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_dataset(keep: float, log_every: int = 20000):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cp = load_permuter_module()
    permuter = cp.ColorPermuter(keep_original=keep)
    orig_getitem = LeRobotDataset.__getitem__
    stats = {"n": 0, "kept": 0}

    def __getitem__(self, idx):
        item = orig_getitem(self, idx)
        colors = cp.label_colors(np.stack([np.asarray(item[f"object_color.{k}"]) for k in BLOCKS])).tolist()
        if len(set(colors)) != 3:
            raise RuntimeError(f"sample {idx}: block colors {colors} are not three distinct palette colors")
        cams = [k for k in CAMERAS if k in item]
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))  # torch RNG differs per worker
        images, mapping = permuter([item[k] for k in cams], colors, rng)
        for k, im in zip(cams, images):
            item[k] = im
        stats["n"] += 1
        stats["kept"] += mapping is None
        if stats["n"] % log_every == 0:
            logging.info("cperm (this worker): %d samples, %.1f%% kept original", stats["n"], 100 * stats["kept"] / stats["n"])
        return item

    LeRobotDataset.__getitem__ = __getitem__


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--cperm_keep", type=float, default=0.2, help="fraction of samples that keep the original colors")
    own, rest = ap.parse_known_args(sys.argv[1:])
    logging.basicConfig(level=logging.INFO)
    logging.info("train_act_cperm: keep original %.2f", own.cperm_keep)
    patch_dataset(own.cperm_keep)

    from lerobot.scripts import lerobot_train

    sys.argv = [sys.argv[0]] + rest
    lerobot_train.main()


if __name__ == "__main__":
    main()
