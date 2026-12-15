"""Run LeRobot training with support for filtered and gripper-weighted sampling."""

import argparse
import csv
import math
import sys

import numpy as np
from torch.utils.data import WeightedRandomSampler

from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.scripts import lerobot_train


class FilteredEpisodeSampler(EpisodeAwareSampler):
    def __init__(
        self,
        dataset_from_indices,
        dataset_to_indices,
        episode_indices_to_use=None,
        **kwargs,
    ):
        if episode_indices_to_use is not None:
            selected = set(episode_indices_to_use)
            starts, ends = [], []
            offset = 0
            for episode, (start, end) in enumerate(
                zip(dataset_from_indices, dataset_to_indices, strict=True)
            ):
                if episode in selected:
                    starts.append(offset)
                    offset += end - start
                    ends.append(offset)
            dataset_from_indices, dataset_to_indices = starts, ends

        super().__init__(dataset_from_indices, dataset_to_indices, **kwargs)


def restrict_to_phase(sampler, dataset, manifest, phase):
    """Keep windows entirely contained in an annotated phase of one episode."""
    rows = dataset.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format(None)[:]
    episodes = np.asarray(rows["episode_index"])
    frames = np.asarray(rows["frame_index"])
    offsets = [offset for offsets in dataset.delta_indices.values() for offset in offsets]
    first_offset, last_offset = min(0, *offsets), max(0, *offsets)
    eligible = np.zeros(len(episodes), dtype=bool)
    with open(manifest, newline="") as file:
        for row in csv.DictReader(file):
            if row["phase"] != phase:
                continue
            episode = int(row["episode_index"])
            start, end = int(row["start_frame"]), int(row["end_frame"])
            if start < 0 or start > end:
                raise ValueError(f"Invalid phase bounds: {row}")
            episode_rows = episodes == episode
            if not episode_rows.any():
                continue  # The user may also filter episodes through LeRobot.
            if end > frames[episode_rows].max():
                raise ValueError(f"Phase extends beyond episode {episode}: {row}")
            eligible |= episode_rows & (frames + first_offset >= start) & (frames + last_offset <= end)

    sampler.indices = [index for index in sampler.indices if eligible[index]]
    if not sampler.indices:
        raise ValueError(f"No complete Diffusion training windows for phase {phase!r}")
    print(f"[phase sampling] {phase}: {len(sampler.indices)} eligible windows", flush=True)
    return sampler


class TransitionWeightedSampler:
    """Sample valid LeRobot anchor indices with extra weight near gripper transitions."""

    def __init__(self, base_sampler, dataset, radius, weight):
        columns = dataset.hf_dataset.select_columns(["episode_index", "action"]).with_format(None)[:]
        episodes = np.asarray(columns["episode_index"])
        is_closed = np.asarray(columns["action"])[:, 7] < 0
        anchors = np.asarray(base_sampler.indices, dtype=np.int64)
        if not len(anchors):
            raise ValueError("No valid LeRobot training windows")

        deltas = [delta for indices in dataset.delta_indices.values() for delta in indices]
        earliest, latest = min(0, *deltas), max(0, *deltas)
        weights = np.ones(len(episodes), dtype=np.float64)
        starts = np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(episodes)], strict=True):
            transitions = start + 1 + np.flatnonzero(
                is_closed[start + 1:end] != is_closed[start:end - 1]
            )
            # Keep LeRobot's usual padding at baseline weight. Give extra weight
            # only to anchors whose complete observation/action window fits.
            for transition in transitions:
                lo = max(start - earliest, transition - radius)
                hi = min(end - latest, transition + radius + 1)
                if lo < hi:
                    weights[lo:hi] = weight

        self.indices = base_sampler.indices
        anchor_weights = weights[anchors]
        self.sampler = WeightedRandomSampler(anchor_weights, len(anchors), replacement=True)
        boosted = np.count_nonzero(anchor_weights > 1)
        print(
            f"[gripper sampling] {boosted}/{len(anchors)} eligible anchors boosted"
            f" ({weight:g}x, radius {radius} frames); sampling with replacement",
            flush=True,
        )

    def __iter__(self):
        return (self.indices[index] for index in self.sampler)

    def __len__(self):
        return len(self.sampler)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--gripper_transition_weight", type=float, default=1.0,
        help="Oversampling multiplier around gripper transitions (1 disables).",
    )
    parser.add_argument("--gripper_transition_radius", type=int, default=20)
    parser.add_argument("--phase_manifest", help="CSV with episode_index,start_frame,end_frame,phase.")
    parser.add_argument("--training_phase", choices=("approach", "grasp", "place"))
    parser.add_argument("--xyz_aux_weight", type=float, default=0.0)
    parser.add_argument(
        "--xyz_aux_block", choices=("green_block", "red_block", "blue_block"), default="green_block",
        help="Target block for XYZ auxiliary supervision.",
    )
    options, train_args = parser.parse_known_args()
    if bool(options.phase_manifest) != bool(options.training_phase):
        parser.error("--phase_manifest and --training_phase must be supplied together")
    if not math.isfinite(options.gripper_transition_weight) or options.gripper_transition_weight < 1:
        parser.error("--gripper_transition_weight must be finite and at least 1")
    if options.gripper_transition_radius < 0:
        parser.error("--gripper_transition_radius must be non-negative")

    if not math.isfinite(options.xyz_aux_weight) or options.xyz_aux_weight < 0:
        parser.error("--xyz_aux_weight must be finite and non-negative")

    block_position_key = f"object_position.{options.xyz_aux_block}"
    sampler = FilteredEpisodeSampler
    if options.gripper_transition_weight > 1 or options.phase_manifest or options.xyz_aux_weight:
        original_make_dataset = lerobot_train.make_dataset
        dataset = None

        def make_dataset(config):
            nonlocal dataset
            if config.dataset.streaming or config.policy.type != "diffusion":
                raise ValueError("Custom sampling requires offline Diffusion training")
            if options.xyz_aux_weight and (config.resume or config.use_rabc or config.peft is not None):
                raise ValueError("XYZ auxiliary supervision supports fresh Diffusion training without RABC or PEFT")
            dataset = original_make_dataset(config)
            if options.xyz_aux_weight:
                if block_position_key not in dataset.meta.features:
                    raise ValueError(f"XYZ supervision requires {block_position_key}")
                # Images and joint state are pre-step; the recorder stores object
                # position post-step. Query the previous row from this episode.
                dataset.delta_indices[block_position_key] = [-1]
            return dataset

        def sampler(*args, **kwargs):
            base_sampler = FilteredEpisodeSampler(*args, **kwargs)
            if options.phase_manifest:
                restrict_to_phase(base_sampler, dataset, options.phase_manifest, options.training_phase)
            if options.gripper_transition_weight > 1:
                return TransitionWeightedSampler(
                    base_sampler, dataset,
                    options.gripper_transition_radius, options.gripper_transition_weight,
                )
            return base_sampler

        lerobot_train.make_dataset = make_dataset

    if options.xyz_aux_weight:
        from diffusion_xyz_supervision import GeometryPreprocessor, enable_xyz_supervision

        original_make_policy = lerobot_train.make_policy
        original_make_processors = lerobot_train.make_pre_post_processors

        def make_policy(*args, **kwargs):
            policy = original_make_policy(*args, **kwargs)
            return enable_xyz_supervision(policy, options.xyz_aux_weight, block_name=options.xyz_aux_block)

        def make_processors(*args, **kwargs):
            preprocess, postprocess = original_make_processors(*args, **kwargs)
            return GeometryPreprocessor(preprocess, block_position_key), postprocess

        lerobot_train.make_policy = make_policy
        lerobot_train.make_pre_post_processors = make_processors

    lerobot_train.EpisodeAwareSampler = sampler
    sys.argv[1:] = train_args
    lerobot_train.main()


if __name__ == "__main__":
    main()
