"""Train ACT with a learned color matcher in the loop: structured end-to-end ACT for Toy Blocks Color Sorting
(exp log 12.22).

The policy is act_cst's ACT (observation.state = 9 joints + 9 target values, block-major one-hot over the bins),
but the 9 target values are no longer given: they are the soft assignment of ``ColorMatcher``
(scripts/advanced/color_matcher.py) on the front image at the start of the episode (an early frame, before the arm
reaches the blocks). Matcher and ACT form one network from pixels to actions, and the action loss reaches the
matcher through the soft assignment, so the whole model is trained end to end. ``--match_weight`` adds the matching
cross-entropy (labels from ``object_color.*``) as an auxiliary loss; 0 trains from the action loss alone.

Start-of-episode images: for every episode, the front image at each of ``--init_frames`` is decoded once and kept at
half resolution, together with ``--init_variants`` - 1 copies recolored by the color-permutation augmentation
(color_permute.py, training color sets only); every training sample draws one of them for its episode.

The 9 values are normalized with the dataset's observation.state stats, as the preprocessor does for the recorded
one-hot. At rollout, scripts/rollout.py ``--matcher_target`` runs the same matcher (weights ``model.matcher.*`` of
the checkpoint) on the first steps of each episode and appends its soft assignment to the joints.

Toy Blocks Color Matching (group proposal setting): ``--matcher block`` uses ``BlockMatcher`` (every block on its own,
loss and reading without the one-block-per-box constraint) and trains everything from scratch (``--policy.type=act``);
``--recolor P`` recolors the start images and the policy images of a share P of the samples (``random_recolor``: one
hue rotation, saturation and brightness per sample). ``--matcher none`` is plain ACT with the same recoloring.

Obeying the target (exp log 12.27): the demonstrations always send the three blocks to three different boxes, so ACT can
also find the box of the held block from the other blocks' targets, from the boxes that are still empty (wrist camera)
and from the arm configuration, and it ignores a target box that already holds a block. Two augmentations make the held
block's own target the only reliable cue (``Counterfactual``):
- ``--decouple P``: in a share P of the samples the targets of the blocks that are not being handled are random boxes;
- ``--counterfactual P``: in a share P of the samples from the carry window (after the lift, before the arm has reached a
  box) the held block's target becomes a random box and the action chunk becomes that of the demonstration that carries
  this block to that box with the closest arm pose at the same frame, its offset to the current arm command fading out
  over the chunk. Images and joints stay those of the sample.
They use only the recorded distinct-color demonstrations; no scene with equal block colors is ever shown.

Usage (WSL, repo root; fine-tune act_cst_v1 with a pretrained matcher):
    uv run python scripts/advanced/train_act_match.py --matcher_init outputs/matcher/matcher_v1.pt --match_weight 1 \
        --dataset.repo_id=local/sorting_v1_tgt --dataset.root=datasets/local/sorting_v1_tgt \
        --policy.path=outputs/train/act_cst_v1/checkpoints/300000/pretrained_model ... (as lerobot-train)
Pass the same own options again on resume: they are not saved (the matcher weights are, in the checkpoint).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
N_JOINTS = 9


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def imagenet_stats():
    return (torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))


def build_bank(repo_id: str, root: str, frames: list[int], variants: int, seed: int = 0):
    """(episodes, len(frames) * variants, 3, 240, 320) uint8 start images, (episodes,) permutation labels."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cm, cp = _load("color_matcher"), _load("color_permute")
    permuter = cp.ColorPermuter(keep_original=0.0)
    rng = np.random.default_rng(seed)
    ds = LeRobotDataset(repo_id, root=root)
    starts = ds.meta.episodes["dataset_from_index"]
    bank, perm = [], []
    t0 = time.time()
    for e in range(ds.meta.total_episodes):
        imgs = []
        for f in frames:
            it = ds[int(starts[e]) + f]
            if int(it["episode_index"]) != e:
                raise RuntimeError(f"episode {e} frame {f}: item of episode {int(it['episode_index'])}")
            colors = cp.label_colors(np.stack([it[f"object_color.{k}"].numpy() for k in BLOCKS + BINS])).tolist()
            img = it["observation.images.front"]
            imgs.append(img)
            for _ in range(variants - 1):
                (im,), _ = permuter([img], colors[:3], rng)
                imgs.append(im)
        x = cm.ColorMatcher.downsample(torch.stack(imgs))
        bank.append((x * 255).round().clamp(0, 255).to(torch.uint8))
        perm.append(cm.PERMS.index(tuple(colors[3:].index(colors[i]) for i in range(3))))
        if e % 50 == 0:
            logging.info("start-image bank: episode %d/%d (%.0f s)", e, ds.meta.total_episodes, time.time() - t0)
    # ds[...] filled LeRobot's process-wide torchcodec decoder cache with open video files. DataLoader workers fork
    # later and would inherit those decoders with the same file descriptors (one shared file offset), so concurrent
    # reads in different workers corrupt each other ("Could not push packet to decoder: Invalid data", 12-16 06:13).
    # Close them here so every worker opens its own.
    from lerobot.datasets.video_utils import _default_decoder_cache

    _default_decoder_cache.clear()
    return torch.stack(bank), torch.tensor(perm)


class Counterfactual:
    """``--decouple`` / ``--counterfactual`` (see the module docstring). Needs demonstrations with one fixed gripper
    schedule (the state machine's), read from the recorded actions."""

    WINDOW = (60, 200)  # frames after the gripper closed on the block

    def __init__(self, root: str, perm_bins: torch.Tensor, decouple: float, share: float, action_stats: dict):
        import pyarrow.parquet as pq

        self.decouple, self.share = decouple, share
        files = sorted(Path(root).glob("data/*/*.parquet"))
        cols = [pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pandas()
                for f in files]
        ep = np.concatenate([c["episode_index"].to_numpy() for c in cols])
        n = len(perm_bins)
        length = len(ep) // n
        if not (np.array_equal(ep, np.repeat(np.arange(n), length))):
            raise RuntimeError("--counterfactual / --decouple need episodes of equal length in order")
        state = np.concatenate([np.stack(c["observation.state"]) for c in cols]).reshape(n, length, -1)[..., :7]
        action = np.concatenate([np.stack(c["action"]) for c in cols]).reshape(n, length, -1)
        switches = [np.flatnonzero(np.abs(np.diff(a[:, 7])) > 0.5) for a in action]
        if any(len(x) != 6 or not np.array_equal(x, switches[0]) for x in switches):
            raise RuntimeError("--counterfactual / --decouple need the same gripper schedule in every episode")
        self.close, self.release = switches[0][0::2].tolist(), switches[0][1::2].tolist()
        self.state = torch.tensor(state, dtype=torch.float32)
        self.action = torch.tensor(action, dtype=torch.float32)
        self.bins = perm_bins  # (episodes, 3) box of every block
        self.length = length
        self.mean = torch.tensor(np.asarray(action_stats["mean"]), dtype=torch.float32)
        self.std = torch.tensor(np.asarray(action_stats["std"]), dtype=torch.float32) + 1e-8
        self.counts = [0, 0]

    def __call__(self, index: torch.Tensor, rows: torch.Tensor, action: torch.Tensor):
        """``rows`` (B, 3, 3) targets, ``action`` (B, chunk, 8) normalized; returns changed copies."""
        rows, action = rows.clone(), action.clone()
        h = action.shape[1]
        for i, g in enumerate(index.view(-1).tolist()):
            e, f = divmod(int(g), self.length)
            held = next((b for b in range(3) if f < self.release[b]), 2)
            if torch.rand(()) < self.decouple:
                for b in range(3):
                    if b != held:
                        rows[i, b] = torch.nn.functional.one_hot(torch.randint(3, ()), 3).to(rows)
            t = f - self.close[held]
            if self.WINDOW[0] <= t <= self.WINDOW[1]:
                self.counts[1] += 1
                if torch.rand(()) < self.share:
                    self.counts[0] += 1
                    box = int(torch.randint(3, ()))
                    rows[i, held] = torch.nn.functional.one_hot(torch.tensor(box), 3).to(rows)
                    if box != int(self.bins[e, held]):
                        dist = (self.state[:, f] - self.state[e, f]).abs().amax(-1)
                        dist[self.bins[:, held] != box] = torch.inf
                        j = int(dist.argmin())
                        x = self.action[j, f : f + h].clone()
                        fade = torch.linspace(1, 0, h)[:, None]
                        x[:, :7] += fade * (self.action[e, f, :7] - self.action[j, f, :7])
                        action[i] = ((x - self.mean) / self.std).to(action)
        return rows, action


IMAGE_KEYS = ("observation.images.front", "observation.images.wrist")


def recolor_batch(batch: dict, cm, prob: float, image_stats: dict) -> dict:
    """Recolor the normalized camera images of a training batch (same draw for both cameras of a sample)."""
    raw = []
    for k in IMAGE_KEYS:
        mean, std = image_stats[k]
        raw.append(batch[k] * std.to(batch[k]) + mean.to(batch[k]))
    batch = dict(batch)
    for k, x in zip(IMAGE_KEYS, cm.random_recolor(raw, prob)):
        mean, std = image_stats[k]
        batch[k] = (x - mean.to(x)) / std.to(x)
    return batch


def patch_plain(prob: float, image_stats: dict) -> None:
    from lerobot.policies.act import modeling_act as M

    cm, orig_forward = _load("color_matcher"), M.ACTPolicy.forward

    def forward(self, batch):
        return orig_forward(self, recolor_batch(batch, cm, prob, image_stats) if self.training else batch)

    M.ACTPolicy.forward = forward


def patch_act(bank, perm_by_ep, mean, std, matcher_init, match_weight, matcher_lr, log_every=1000, matcher="perm",
              recolor=0.0, image_stats=None, counterfactual=None):
    from lerobot.policies.act import modeling_act as M
    from lerobot.utils.constants import OBS_STATE

    cm = _load("color_matcher")
    orig_init, orig_forward = M.ACTPolicy.__init__, M.ACTPolicy.forward
    stats = {"n": 0, "l1": 0.0, "ce": 0.0, "acc": 0.0, "conf": 0.0}

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.model.matcher = cm.BlockMatcher() if matcher == "block" else cm.ColorMatcher()
        if matcher_init:
            self.model.matcher.load_state_dict(torch.load(matcher_init, map_location="cpu")["state_dict"])
            logging.info("matcher initialized from %s", matcher_init)

    def get_optim_params(self):
        groups = [
            {"params": [p for n, p in self.named_parameters()
                        if not n.startswith(("model.backbone", "model.matcher")) and p.requires_grad]},
            {"params": [p for n, p in self.named_parameters() if n.startswith("model.backbone") and p.requires_grad],
             "lr": self.config.optimizer_lr_backbone},
            {"params": [p for n, p in self.named_parameters() if n.startswith("model.matcher") and p.requires_grad],
             "lr": matcher_lr},
        ]
        return groups

    def forward(self, batch):
        state = batch[OBS_STATE]
        if state.shape[-1] != N_JOINTS + 9:
            raise RuntimeError(f"observation.state has {state.shape[-1]} values, expected {N_JOINTS} joints + 9 targets")
        ep = batch["episode_index"].view(-1).long().cpu()
        pick = torch.randint(0, bank.shape[1], (len(ep),))
        imgs = bank[ep, pick].to(state.device, non_blocking=True).float() / 255
        if recolor > 0 and self.training:
            (imgs,) = cm.random_recolor([imgs], recolor)
            batch = recolor_batch(batch, cm, recolor, image_stats)
        logits = self.model.matcher(imgs)
        soft = self.model.matcher.soft_target(logits)
        batch = dict(batch)
        if counterfactual is not None and self.training:
            rows, batch["action"] = counterfactual(batch["index"], soft.view(-1, 3, 3), batch["action"])
            soft = rows.flatten(1)
        batch[OBS_STATE] = torch.cat([state[:, :N_JOINTS], (soft - mean.to(soft)) / std.to(soft)], -1)
        loss, loss_dict = orig_forward(self, batch)
        target = perm_by_ep[ep].to(state.device)
        if matcher == "block":
            bins = torch.tensor(cm.PERMS, device=target.device)[target]
            ce = cm.block_loss(logits, bins)
            acc = (logits.argmax(-1) == bins).all(-1).float().mean()
        else:
            ce = cm.matching_loss(logits, target)
            acc = (cm.ColorMatcher.perm_scores(logits).argmax(-1) == target).float().mean()
        if match_weight > 0:
            loss = loss + match_weight * ce
        loss_dict.update(match_ce=ce.item(), match_acc=acc.item())
        if self.training:
            stats["n"] += 1; stats["l1"] += loss_dict["l1_loss"]; stats["ce"] += ce.item(); stats["acc"] += acc.item()
            stats["conf"] += soft.view(-1, 3, 3).max(-1).values.mean().item()
            if stats["n"] % log_every == 0:
                k = log_every
                logging.info("match: last %d steps l1 %.4f match_ce %.3f match_acc %.3f mean max-prob %.3f tau %.3f",
                             k, stats["l1"] / k, stats["ce"] / k, stats["acc"] / k, stats["conf"] / k,
                             self.model.matcher.log_tau.exp().item())
                stats.update(l1=0.0, ce=0.0, acc=0.0, conf=0.0)
        return loss, loss_dict

    M.ACTPolicy.__init__ = __init__
    M.ACTPolicy.get_optim_params = get_optim_params
    M.ACTPolicy.forward = forward


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--matcher_init", default="", help="color_matcher.py checkpoint; empty: random init")
    ap.add_argument("--match_weight", type=float, default=1.0, help="weight of the matching cross-entropy; 0: action loss only")
    ap.add_argument("--matcher_lr", type=float, default=1e-4)
    ap.add_argument("--init_frames", default="10,20,30,40,50")
    ap.add_argument("--init_variants", type=int, default=4, help="original + recolored copies of every start image")
    ap.add_argument("--matcher", choices=["perm", "block", "none"], default="perm")
    ap.add_argument("--decouple", type=float, default=0.0, help="share of samples with random targets for the other blocks")
    ap.add_argument("--counterfactual", type=float, default=0.0, help="share of carry-window samples sent to a random box")
    ap.add_argument("--recolor", type=float, default=0.0, help="share of the samples recolored by random_recolor")
    own, rest = ap.parse_known_args(sys.argv[1:])
    logging.basicConfig(level=logging.INFO)
    roots = [a.split("=", 1)[1] for a in rest if a.startswith("--dataset.root=")]
    repos = [a.split("=", 1)[1] for a in rest if a.startswith("--dataset.repo_id=")]
    configs = [a.split("=", 1)[1] for a in rest if a.startswith("--config_path=")]
    if not roots and configs:  # resume
        with open(configs[0]) as f:
            d = json.load(f)["dataset"]
        roots, repos = [d["root"]], [d["repo_id"]]
    if not roots or not repos:
        raise SystemExit("--dataset.repo_id and --dataset.root (or --config_path with --resume=true) are required")
    logging.info("train_act_match: %s", vars(own))
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    stats = LeRobotDatasetMetadata(repos[0], root=roots[0]).stats
    image_stats = {k: imagenet_stats() for k in IMAGE_KEYS}  # LeRobot's default, dataset.use_imagenet_stats
    if own.matcher == "none":
        patch_plain(own.recolor, image_stats)
        from lerobot.scripts import lerobot_train

        sys.argv = [sys.argv[0]] + rest
        return lerobot_train.main()
    st = stats["observation.state"]
    mean = torch.tensor(np.asarray(st["mean"]), dtype=torch.float32)[N_JOINTS:]
    std = torch.tensor(np.asarray(st["std"]), dtype=torch.float32)[N_JOINTS:] + 1e-8  # normalizer eps
    bank, perm = build_bank(repos[0], roots[0], [int(f) for f in own.init_frames.split(",")], own.init_variants)
    logging.info("start-image bank %s (%.2f GB), permutation counts %s", tuple(bank.shape), bank.numel() / 1e9,
                 np.bincount(perm.numpy(), minlength=6).tolist())
    counterfactual = None
    if own.decouple > 0 or own.counterfactual > 0:
        perms = torch.tensor(_load("color_matcher").PERMS)
        counterfactual = Counterfactual(roots[0], perms[perm], own.decouple, own.counterfactual, stats["action"])
        logging.info("counterfactual: gripper closes %s, releases %s", counterfactual.close, counterfactual.release)
    patch_act(bank, perm, mean, std, own.matcher_init, own.match_weight, own.matcher_lr, matcher=own.matcher,
              recolor=own.recolor, image_stats=image_stats, counterfactual=counterfactual)

    from lerobot.scripts import lerobot_train

    sys.argv = [sys.argv[0]] + rest
    lerobot_train.main()


if __name__ == "__main__":
    main()
