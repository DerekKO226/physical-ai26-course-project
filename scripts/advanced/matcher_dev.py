"""Offline check of ``BlockMatcher`` on the development images of the four color-matching cases (no simulator).

Development images: outputs/cm_dev/{seen,novel,same2,same1}.npz, new block positions with seed 7 (not the evaluation
seed 42), written by preview_color_sorting.py ``--npz``.

    eval: matcher weights of an ACT checkpoint (``model.matcher.*``) or of ``fit``
    fit:  train the matcher alone (matching loss, random_recolor) on a recorded dataset, as a quick preview of what
          train_act_match.py ``--matcher block`` can reach; reports the dev accuracy during training

    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/advanced/matcher_dev.py eval --ckpt outputs/train/JOB/checkpoints/020000/pretrained_model
    .venv/bin/python scripts/advanced/matcher_dev.py fit --root datasets/local/matching_v1 --out outputs/matcher/cm_preview.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CASES = ("seen", "novel", "same2", "same1")
DEV = HERE.parents[1] / "outputs" / "cm_dev"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cm = _load("color_matcher")


def dev_sets():
    out = {}
    for c in CASES:
        d = np.load(DEV / f"{c}.npz")
        x = torch.from_numpy(d["front"]).permute(0, 3, 1, 2).float() / 255
        out[c] = (cm.ColorMatcher.downsample(x), torch.from_numpy(d["target"]).long(), d["blocks"], d["bins"])
    return out


@torch.no_grad()
def report(model, sets, device, verbose=False) -> str:
    model.eval()
    parts = []
    for c, (x, t, blocks, bins) in sets.items():
        logits = torch.cat([model(b.to(device)).cpu() for b in x.split(20)])
        ok = logits.argmax(-1) == t
        conf = logits.softmax(-1).max(-1).values
        parts.append(f"{c} {int(ok.all(1).sum())}/{len(ok)} (blocks {ok.float().mean():.3f}, conf {conf.mean():.2f})")
        if verbose:
            for i, j in (~ok).nonzero().tolist():
                parts.append(f"    {c} scene {i} {cm.BLOCKS[j]} {blocks[i, j]}: chose {bins[i, logits[i, j].argmax()]},"
                             f" boxes {'/'.join(bins[i])}, conf {conf[i, j]:.2f}")
    model.train()
    return ("\n" if verbose else " | ").join(parts)


def load_state(path: Path) -> dict:
    if path.is_dir():
        from safetensors.torch import load_file

        k = "model.matcher."
        return {n[len(k):]: v for n, v in load_file(path / "model.safetensors").items() if n.startswith(k)}
    return torch.load(path, map_location="cpu")["state_dict"]


def start_images(root: str, frames: list[int]):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/" + Path(root).name, root=root)
    x, t = [], []
    for e, s in enumerate(ds.meta.episodes["dataset_from_index"]):
        items = [ds[int(s) + f] for f in frames]
        assert all(int(it["episode_index"]) == e for it in items)
        x.append(cm.ColorMatcher.downsample(torch.stack([it["observation.images.front"] for it in items])))
        col = torch.stack([items[0][f"object_color.{k}"] for k in cm.BLOCKS + cm.BINS]).float()
        dist = torch.cdist(col[:3], col[3:])
        assert dist.min(1).values.max() < 1e-3, f"episode {e}: a block has no box of its color"
        t.append(dist.argmin(1))
    return torch.stack(x), torch.stack(t)


def fit(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    x, t = start_images(args.root, [int(f) for f in args.frames.split(",")])
    print(f"{len(x)} episodes, device {device}", flush=True)
    sets, model = dev_sets(), cm.BlockMatcher().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    t0, acc, ce_sum = time.time(), 0.0, 0.0
    for step in range(1, args.steps + 1):
        ep = torch.randint(0, len(x), (args.batch,))
        img = x[ep, torch.randint(0, x.shape[1], (args.batch,))].to(device)
        y = t[ep].to(device)
        (img,) = cm.random_recolor([img], args.recolor)
        logits = model(img)
        loss = cm.block_loss(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        acc += (logits.argmax(-1) == y).all(-1).float().mean().item(); ce_sum += loss.item()
        if step % args.every == 0:
            print(f"step {step} ({time.time() - t0:.0f} s) train ce {ce_sum / args.every:.3f} acc {acc / args.every:.3f}"
                  f" | {report(model, sets, device)}", flush=True)
            acc = ce_sum = 0.0
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "args": vars(args)}, args.out)
    print(report(model, sets, device, verbose=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--root", required=True)
    f.add_argument("--out", default="")
    f.add_argument("--frames", default="20,30,40,50,60")
    f.add_argument("--steps", type=int, default=3000)
    f.add_argument("--batch", type=int, default=8)
    f.add_argument("--lr", type=float, default=1e-4)
    f.add_argument("--recolor", type=float, default=0.8)
    f.add_argument("--every", type=int, default=250)
    f.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "fit":
        return fit(args)
    model = cm.BlockMatcher()
    model.load_state_dict(load_state(args.ckpt))
    print(report(model, dev_sets(), "cpu", verbose=True))


if __name__ == "__main__":
    main()
