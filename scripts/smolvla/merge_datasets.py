"""Merge the collected toy-blocks datasets into the training sets.

    uv run python scripts/smolvla/merge_datasets.py

toyblocks-curobo-only = toyblocks-curobo + toyblocks-topup   (194 episodes)
toyblocks-all         = toyblocks-ik + toyblocks-curobo-only (310 episodes, 609,416 frames; trains v5)
"""

import os

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = "datasets/local"
os.environ.setdefault("HF_LEROBOT_HOME", os.path.abspath("datasets"))


def merge(parts: list[str], out: str) -> None:
    datasets = [LeRobotDataset(f"local/{name}", root=f"{ROOT}/{name}") for name in parts]
    merged = merge_datasets(datasets, output_repo_id=f"local/{out}", output_dir=f"{ROOT}/{out}")
    print(f"{out}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames")


merge(["toyblocks-curobo", "toyblocks-topup"], "toyblocks-curobo-only")
merge(["toyblocks-ik", "toyblocks-curobo-only"], "toyblocks-all")
