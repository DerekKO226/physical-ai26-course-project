"""Build a local Toy Blocks dataset from scripted and recovery demonstrations."""

from pathlib import Path
from tempfile import TemporaryDirectory

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    datasets_root = Path(__file__).resolve().parents[1] / "datasets"
    source_ids = (
        "yulingling/toy-blocks-v1",
        "yulingling/toy-blocks-recovery-dualcam",
        "yulingling/toy-blocks-recovery-part2",
    )
    output_id = "yulingling/toy-blocks-v1-recovery"
    output_path = datasets_root / output_id
    if output_path.exists():
        raise FileExistsError(f"Merged dataset already exists: {output_path}")

    sources = [
        LeRobotDataset(repo_id, root=datasets_root / repo_id, download_videos=False)
        for repo_id in source_ids
    ]
    expected_episodes = sum(dataset.num_episodes for dataset in sources)
    expected_frames = sum(dataset.num_frames for dataset in sources)

    with TemporaryDirectory(prefix=".toy-blocks-merge-", dir=output_path.parent) as staging:
        merged_path = Path(staging) / output_path.name
        merged = merge_datasets(sources, output_id, output_dir=merged_path)
        if (merged.num_episodes, merged.num_frames) != (expected_episodes, expected_frames):
            raise RuntimeError("Merged episode or frame count differs from source totals")
        merged_path.rename(output_path)

    print(f"Saved {expected_episodes} episodes and {expected_frames} frames to {output_path}")


if __name__ == "__main__":
    main()
