"""Fit a stopping classifier on frozen Approach image features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from diffusion_xyz_supervision import geometry_visual_features, make_xyz_head


class ReadyToDescendPredictor:
    def __init__(self, policy, path):
        self.policy = policy
        parameter = next(policy.parameters())
        self.head = make_xyz_head(policy, output_dim=1).to(parameter).eval()
        with safe_open(path, framework="pt", device="cpu") as weights:
            self.metadata = weights.metadata() or {}
        self.head.load_state_dict(load_file(path))

    @torch.inference_mode()
    def __call__(self, batch):
        return self.head(geometry_visual_features(self.policy, batch)).squeeze(-1).sigmoid()


def select_examples(dataset):
    rows = dataset.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format(None)[:]
    episode_ids = np.asarray(rows["episode_index"])
    frame_ids = np.asarray(rows["frame_index"])
    train, validation = [], []
    for i, episode in enumerate(np.unique(episode_ids)):
        indices = np.flatnonzero(episode_ids == episode)
        indices = indices[np.argsort(frame_ids[indices])]
        if len(indices) < 24:
            continue
        group = validation if i % 6 == 0 else train
        # Terminal frames are proxy positives; leave the preceding 17 frames unlabeled.
        group.extend((int(index), 1) for index in indices[-3:])
        candidates = indices[:-20]
        selected = np.linspace(0, len(candidates) - 1, 6, dtype=int)
        group.extend((int(index), 0) for index in np.unique(candidates[selected]))
    if not train or not validation:
        raise ValueError("Need enough recorded episodes for both training and held-out validation")
    return train, validation


def extract_features(dataset, examples, policy, preprocess):
    from torch.utils.data import DataLoader, Subset

    indices, labels = zip(*examples, strict=True)
    loader = DataLoader(Subset(dataset, indices), batch_size=8)
    input_keys = policy.config.input_features
    features = []
    with torch.no_grad():
        for batch in loader:
            batch = preprocess({key: batch[key] for key in input_keys})
            features.append(geometry_visual_features(policy, batch))
    visual = torch.cat(features)
    return visual, visual.new_tensor(labels)


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.dataset_root / "meta/info.json").is_file():
        raise FileNotFoundError(args.dataset_root / "meta/info.json")
    torch.manual_seed(42)
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root, video_backend="pyav")
    policy = DiffusionPolicy.from_pretrained(args.checkpoint, local_files_only=True).to(args.device).eval()
    preprocess, _ = make_pre_post_processors(
        policy.config, pretrained_path=str(args.checkpoint),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    training, validation = select_examples(dataset)
    print(f"Extracting image features for {len(training)} training and {len(validation)} validation frames", flush=True)
    train_features, train_labels = extract_features(dataset, training, policy, preprocess)
    val_features, val_labels = extract_features(dataset, validation, policy, preprocess)
    head = make_xyz_head(policy, output_dim=1).to(train_features)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    pos_weight = (train_labels == 0).sum() / (train_labels == 1).sum()
    for _ in range(200):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            head(train_features).squeeze(-1), train_labels, pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        ready = head(val_features).squeeze(-1).sigmoid() >= 0.8
        positives = val_labels == 1
        negatives = ~positives
        print(f"Held-out proxy positives accepted: {(ready & positives).sum().item()}/{positives.sum().item()}")
        print(f"Held-out proxy negatives accepted: {(ready & negatives).sum().item()}/{negatives.sum().item()}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: value.detach().cpu().contiguous() for name, value in head.state_dict().items()},
        str(args.output),
        metadata={"target": "blue_block", "base_checkpoint": str(args.checkpoint.resolve())},
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
