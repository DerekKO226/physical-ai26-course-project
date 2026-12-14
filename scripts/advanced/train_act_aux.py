"""Train ACT on Toy Blocks Color Sorting with an auxiliary target-bin loss and decision-frame weighting.

ACT has to tell from the images which bin the block in hand goes to, and that decision shows in the actions only
over a short stretch after each grasp (experiment_log 12.8, 12.14). Two additions, both only at training time:

- Auxiliary loss (``--aux_weight``): a small head on the encoder output at the robot state token predicts the target
  bin of the block being handled (3 classes). Two guards (v2, after review 12-14):
  (1) the head reads a second encoder pass whose latent token is z = 0, as at inference. In the normal training
  pass the latent z is encoded from the future actions, so a head on that pass could read the answer from z;
  (2) the loss only covers frames before the trajectories part (``--aux_end``: from the previous release up to
  close + aux_end), where the bin must be read from the images; later the joint state gives it away.
  Labels come from the recorded ``object_color.*``
  columns; the block being handled follows from the frame index (the state machine's gripper timing is the same in
  every episode, checked when the labels are built). The head is not used at inference; its weights are saved
  with the checkpoint and ignored when the policy is loaded (``from_pretrained`` loads with ``strict=False``).
- Decision-frame weighting (``--key_weight``, ``--key_window``): the L1 loss of frames ``close + [start, end)``
  after each grasp counts ``key_weight`` times (weighted mean over the batch). With chunk size 100 the trajectories
  to the three bins part at about close + 130, so the default window covers the chunks that contain the parting
  until the arm's heading shows in the joint state.

The rest of the command line goes to ``lerobot-train`` unchanged; ``--dataset.root`` must be given (on resume it is
read from ``--config_path``). Pass the same ``--aux_weight`` / ``--key_*`` / ``--aux_end`` again on resume: they are not saved.

Usage (WSL, repo root):
    uv run python scripts/advanced/train_act_aux.py --aux_weight 1 --key_weight 3 \
        --dataset.repo_id=local/<ds> --dataset.root=datasets/local/<ds> --policy.type=act ... (as lerobot-train)
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

BLOCKS = ("bridge", "cylinder", "triangle")  # pick order of the state machine
BINS = ("bin_1", "bin_2", "bin_3")
CLOSE_FRAMES = (345, 1155, 1965)  # gripper closes on each block
OPEN_FRAMES = (775, 1585, 2395)  # gripper opens over the bin


def build_labels(root: str, key_window: tuple[int, int], key_weight: float, aux_end: int):
    """Per global frame index: target bin of the block being handled (-2 where the aux loss is off), and the L1 weight."""
    cols = ["index", "episode_index", "frame_index", "action"] + [f"object_color.{k}" for k in BLOCKS + BINS]
    files = sorted(glob.glob(f"{root}/data/*/*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    t = pa.concat_tables([pq.read_table(f, columns=cols) for f in files])
    n = len(t)
    index = t["index"].to_numpy()
    frame = t["frame_index"].to_numpy()
    episode = t["episode_index"].to_numpy()
    grip = np.asarray(t["action"].combine_chunks().flatten().to_numpy()).reshape(n, -1)[:, -1]
    color = {k: np.asarray(t[f"object_color.{k}"].combine_chunks().flatten().to_numpy()).reshape(n, 3) for k in BLOCKS + BINS}

    expected = sorted(CLOSE_FRAMES + OPEN_FRAMES)
    for ep in np.unique(episode):
        rows = np.flatnonzero(episode == ep)
        rows = rows[np.argsort(frame[rows])]
        changes = (frame[rows][1:][np.diff(grip[rows]) != 0]).tolist()
        if changes != expected:
            raise SystemExit(f"episode {ep}: gripper changes at {changes}, expected {expected}")

    block = np.searchsorted(np.array(OPEN_FRAMES), frame, side="right").clip(max=len(BLOCKS) - 1)  # handled block
    target = np.full(n, -1, dtype=np.int64)
    for bi, b in enumerate(BLOCKS):
        rows = block == bi
        for ki, k in enumerate(BINS):
            same = np.all(np.abs(color[b] - color[k]) < 1e-3, axis=1)
            target[rows & same] = ki
    if (target < 0).any():
        raise SystemExit(f"{(target < 0).sum()} frames without a bin of the handled block's color")

    pre_fork = np.zeros(n, dtype=bool)  # frames of each block up to close + aux_end
    for bi, close in enumerate(CLOSE_FRAMES):
        pre_fork |= (block == bi) & (frame < close + aux_end)
    aux_frac = pre_fork.mean()
    target[~pre_fork] = -2

    weight = np.ones(n, dtype=np.float32)
    for close in CLOSE_FRAMES:
        weight[(frame >= close + key_window[0]) & (frame < close + key_window[1])] = key_weight

    size = int(index.max()) + 1
    target_by_index = np.full(size, -1, dtype=np.int64)
    weight_by_index = np.zeros(size, dtype=np.float32)
    target_by_index[index] = target
    weight_by_index[index] = weight
    logging.info(
        "aux labels: %d frames, aux frames %.1f%% (up to close + %d), target bin counts %s, key frames %.1f%% (weight %g)",
        n, 100 * aux_frac, aux_end, np.bincount(target[target >= 0], minlength=3).tolist(), 100 * (weight != 1).mean(), key_weight,
    )
    return torch.from_numpy(target_by_index), torch.from_numpy(weight_by_index)


def patch_act(target_by_index: torch.Tensor, weight_by_index: torch.Tensor, aux_weight: float, log_every: int = 1000):
    from lerobot.policies.act import modeling_act as M
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    orig_init = M.ACTPolicy.__init__
    stats = {"n": 0, "ce": 0.0, "acc": 0.0, "l1": 0.0, "kld": 0.0, "m": 0}

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        d = self.config.dim_model
        self.model.aux_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, len(BINS)))
        model = self.model
        model._aux_capture = True

        def hook(m, args, kwargs, out):  # keep the encoder inputs of the normal pass for the z = 0 aux pass
            if model._aux_capture:
                model._aux_encoder_in = (args[0], kwargs.get("pos_embed"))

        model.encoder.register_forward_hook(hook, with_kwargs=True)

    def forward(self, batch):
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)

        idx = batch["index"].view(-1).long().cpu()
        target = target_by_index[idx].to(actions_hat.device)
        weight = weight_by_index[idx].to(actions_hat.device)
        if (target == -1).any():
            raise RuntimeError("batch index outside the labelled dataset")
        on = target >= 0

        l1_each = (
            F.l1_loss(batch[ACTION], actions_hat, reduction="none") * ~batch["action_is_pad"].unsqueeze(-1)
        ).mean(dim=(1, 2))
        l1_loss = (l1_each * weight).sum() / weight.sum()
        if on.any():
            tokens, pos = self.model._aux_encoder_in  # (S, B, D); token 0 is the latent
            tokens = tokens[:, on]
            zero = torch.zeros(tokens.shape[1], self.config.latent_dim, device=tokens.device, dtype=torch.float32)
            tokens = torch.cat([self.model.encoder_latent_input_proj(zero).to(tokens.dtype).unsqueeze(0), tokens[1:]])
            self.model._aux_capture = False
            try:
                out0 = self.model.encoder(tokens, pos_embed=pos)
            finally:
                self.model._aux_capture = True
            logits = self.model.aux_head(out0[1])  # robot state token, (B_on, D)
            ce = F.cross_entropy(logits.float(), target[on])
            acc = (logits.argmax(-1) == target[on]).float().mean()
        else:
            ce = acc = actions_hat.new_zeros(())

        loss_dict = {"l1_loss": l1_loss.item(), "aux_ce": ce.item(), "aux_acc": acc.item()}
        loss = l1_loss + aux_weight * ce
        if self.config.use_vae:
            mean_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = mean_kld.item()
            loss = loss + mean_kld * self.config.kl_weight

        if self.training:
            stats["n"] += 1; stats["l1"] += l1_each.mean().item(); stats["kld"] += loss_dict.get("kld_loss", 0.0)
            if on.any():
                stats["m"] += 1; stats["ce"] += ce.item(); stats["acc"] += acc.item()
            if stats["n"] % log_every == 0:
                k = log_every; m = max(stats["m"], 1)
                logging.info("aux: last %d steps l1 %.4f kld %.4f aux_ce %.3f aux_acc %.3f (z=0, pre-fork frames)",
                             k, stats["l1"] / k, stats["kld"] / k, stats["ce"] / m, stats["acc"] / m)
                stats.update(ce=0.0, acc=0.0, l1=0.0, kld=0.0, m=0)
        return loss, loss_dict

    M.ACTPolicy.__init__ = __init__
    M.ACTPolicy.forward = forward


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--aux_weight", type=float, default=1.0)
    ap.add_argument("--key_weight", type=float, default=3.0)
    ap.add_argument("--key_window", default="30,230", help="frames after each close, start,end")
    ap.add_argument("--aux_end", type=int, default=130, help="aux loss on frames up to close + aux_end (trajectories part at about +130)")
    own, rest = ap.parse_known_args(sys.argv[1:])
    roots = [a.split("=", 1)[1] for a in rest if a.startswith("--dataset.root=")]
    configs = [a.split("=", 1)[1] for a in rest if a.startswith("--config_path=")]
    if not roots and configs:  # resume: the dataset root is in the saved train config
        with open(configs[0]) as f:
            roots = [json.load(f)["dataset"]["root"]]
    if not roots:
        raise SystemExit("--dataset.root=<dir> (or --config_path=<train_config.json> with --resume=true) is required")
    logging.basicConfig(level=logging.INFO)
    logging.info("train_act_aux: aux_weight %g, key_weight %g, key_window %s, aux_end %d", own.aux_weight, own.key_weight, own.key_window, own.aux_end)
    window = tuple(int(x) for x in own.key_window.split(","))
    target, weight = build_labels(roots[0], window, own.key_weight, own.aux_end)
    patch_act(target, weight, own.aux_weight)

    from lerobot.scripts import lerobot_train

    sys.argv = [sys.argv[0]] + rest
    lerobot_train.main()


if __name__ == "__main__":
    main()
