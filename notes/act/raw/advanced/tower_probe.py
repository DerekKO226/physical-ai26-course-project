"""Can a frozen vision tower + a small head read the color assignment from the front camera on unseen layouts? (CPU)

Question (exp log 12.20): end-to-end ACT (ResNet18 backbone) and its aux head memorize the 100 training layouts of
sorting_paired_v1 and do not tell the target bin on unseen layouts. Is a stronger pretrained tower better at it?

For each tower, front images of early frames (arm not yet near the blocks) are encoded once and the patch grid is
average pooled to GRID. Label: the permutation block -> bin (6 classes; bridge, cylinder, triangle in pick order).
Heads, trained on the frozen features:
  - linear: logistic regression on the mean-pooled feature
  - attn: Linear(D, 128) + position embedding + 2 transformer layers + CLS token, so it can compare regions
Train sets: paired (sorting_paired_v1, as csp / aux2) or all (sorting_paired_v1 + sorting_v1). 10% of the training
scenes (episodes grouped by block start positions, so the 3 paired episodes of a layout stay together) are held out
for early stopping. Test: sorting_val (40 episodes, never trained on) at frame 15, and for the
paired train set also sorting_v1. Reported per block (bridge is the cleanest color test) with an episode bootstrap CI.

usage: .venv/bin/python notes/act/raw/advanced/tower_probe.py extract --tower dinov2_s
       .venv/bin/python notes/act/raw/advanced/tower_probe.py fit --tower dinov2_s
cache: outputs/latent/tower/<tower>/<dataset>.npz
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
PERMS = list(itertools.permutations(range(3)))  # perm[i] = bin of block i
GRID = (12, 16)
TRAIN_FRAMES = (15, 60, 120, 200)
TEST_FRAME = 15
CACHE = Path("outputs/latent/tower")
DATASETS = {"sorting_paired_v1": TRAIN_FRAMES, "sorting_v1": TRAIN_FRAMES, "sorting_val": (TEST_FRAME,)}

TOWERS = {
    # name: (loader, input size (H, W), mean, std)
    "resnet18": ("torchvision", (480, 640), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "dinov2_s": ("facebook/dinov2-small", (336, 448), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "siglip_b": ("google/siglip-base-patch16-224", (320, 416), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


class Tower(nn.Module):
    def __init__(self, name):
        super().__init__()
        src, self.size, mean, std = TOWERS[name]
        self.name = name
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        if name == "resnet18":
            import torchvision
            from torchvision.models._utils import IntermediateLayerGetter

            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.net = IntermediateLayerGetter(m, return_layers={"layer4": "out"})
        elif name.startswith("dinov2"):
            from transformers import AutoModel

            self.net = AutoModel.from_pretrained(src)
        else:
            from transformers import SiglipVisionModel

            self.net = SiglipVisionModel.from_pretrained(src)
        self.eval()

    @torch.no_grad()
    def forward(self, img):  # (B, 3, H, W) in [0, 1] -> (B, gh * gw, D)
        x = F.interpolate(img, size=self.size, mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.name == "resnet18":
            fm = self.net(x)["out"]
        else:
            if self.name.startswith("dinov2"):
                h = self.net(pixel_values=x).last_hidden_state[:, 1:]  # drop CLS (dinov2 small has no registers)
                p = 14
            else:
                h = self.net(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
                p = 16
            gh, gw = self.size[0] // p, self.size[1] // p
            fm = h.transpose(1, 2).reshape(len(x), -1, gh, gw)
        return F.adaptive_avg_pool2d(fm, GRID).flatten(2).transpose(1, 2)


def labels_of(item):
    colors = {k: tuple(np.round(item[f"object_color.{k}"].numpy(), 3)) for k in BLOCKS + BINS}
    perm = tuple(BINS.index(next(b for b in BINS if colors[b] == colors[k])) for k in BLOCKS)
    return PERMS.index(perm)


def extract(tower_name, batch=8):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tower = Tower(tower_name)
    out_dir = CACHE / tower_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in DATASETS.items():
        out = out_dir / f"{name}.npz"
        if out.exists():
            print(f"{out} exists, skip", flush=True)
            continue
        ds = LeRobotDataset(f"local/{name}", root=f"datasets/local/{name}")
        starts = ds.meta.episodes["dataset_from_index"]
        samples = [(e, f) for e in range(ds.meta.total_episodes) for f in frames]
        feats, y, ep, fr = [], [], [], []
        t0 = time.time()
        for s in range(0, len(samples), batch):
            chunk = samples[s : s + batch]
            items = [ds[int(starts[e]) + f] for e, f in chunk]
            img = torch.stack([it["observation.images.front"] for it in items]).float()
            feats.append(tower(img).half().numpy())
            y += [labels_of(it) for it in items]
            ep += [e for e, _ in chunk]
            fr += [f for _, f in chunk]
            if s // batch % 25 == 0:
                print(f"  {tower_name} {name}: {s + len(chunk)}/{len(samples)} ({time.time() - t0:.0f} s)", flush=True)
        np.savez(out, feats=np.concatenate(feats), y=np.array(y), ep=np.array(ep), frame=np.array(fr))
        print(f"wrote {out}", flush=True)


class AttnHead(nn.Module):
    def __init__(self, d_in, n_tok, d=128, layers=2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, len(PERMS))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        x = torch.cat([self.cls.expand(len(x), -1, -1), self.proj(x)], 1) + self.pos
        return self.out(self.enc(x)[:, 0])


class LinearHead(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.out = nn.Linear(d_in, len(PERMS))

    def forward(self, x):
        return self.out(self.norm(x.mean(1)))


def train_head(kind, xtr, ytr, xva, yva, seed=0, epochs=150, patience=25):
    torch.manual_seed(seed)
    head = AttnHead(xtr.shape[2], xtr.shape[1]) if kind == "attn" else LinearHead(xtr.shape[2])
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4 if kind == "attn" else 1e-3, weight_decay=0.05)
    best, best_state, bad = -1.0, None, 0
    n = len(xtr)
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(n).split(64):
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(head, xva, yva)[0].mean()
        if acc > best:
            best, best_state, bad = acc, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    return head, best


@torch.no_grad()
def evaluate(head, x, y):
    head.eval()
    pred = torch.cat([head(x[i : i + 256]).argmax(-1) for i in range(0, len(x), 256)])
    return (pred == y).numpy(), pred.numpy()


def per_block(pred, y):
    p = np.array(PERMS)
    return [(p[pred][:, i] == p[y][:, i]) for i in range(3)]


def load(tower, name, frames=None):
    d = np.load(CACHE / tower / f"{name}.npz")
    sel = np.ones(len(d["y"]), bool) if frames is None else np.isin(d["frame"], frames)
    return torch.tensor(d["feats"][sel]).float(), torch.tensor(d["y"][sel]), d["ep"][sel]


def scene_ids(name):
    """Per episode of dataset ``name``: a scene id, equal for episodes with the same block start positions (the paired
    recording keeps a layout for 3 episodes, exp log 12.11); compared within 0.1 mm as check_sorting.py --paired."""
    import glob

    import pandas as pd

    files = sorted(glob.glob(f"datasets/local/{name}/data/**/*.parquet", recursive=True))
    cols = ["episode_index", "frame_index"] + [f"object_position.{b}" for b in BLOCKS]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    d = d[d.frame_index == 0].sort_values("episode_index")
    starts = np.stack([np.concatenate([np.asarray(r[f"object_position.{b}"])[:2] for b in BLOCKS]) for _, r in d.iterrows()])
    ids, reps = np.zeros(len(starts), int), []
    for i, s in enumerate(starts):
        k = next((k for k, r in enumerate(reps) if np.abs(r - s).max() < 1e-4), None)
        if k is None:
            k = len(reps)
            reps.append(s)
        ids[i] = k
    assert (d.episode_index.values == np.arange(len(ids))).all()
    return ids


def boot_ci(ok, ep, rng, n=2000):
    eps = np.unique(ep)
    by = np.array([ok[ep == e].mean() for e in eps])
    bs = [by[rng.integers(0, len(eps), len(eps))].mean() for _ in range(n)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fit(tower):
    rng = np.random.default_rng(0)
    regimes = {"paired": ["sorting_paired_v1"], "all": ["sorting_paired_v1", "sorting_v1"]}
    print(f"=== tower {tower}, grid {GRID}, train frames {TRAIN_FRAMES}, test frame {TEST_FRAME}")
    print("    accuracy: perm = all three blocks right (chance 17%); bridge chance 33%; cylinder 50% if the first is known")
    for regime, names in regimes.items():
        parts = [load(tower, nm) for nm in names]
        x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts])
        ep = np.concatenate([p[2] + 10000 * i for i, p in enumerate(parts)])
        scene = np.concatenate([scene_ids(nm)[p[2]] + 100000 * i for i, (nm, p) in enumerate(zip(names, parts))])
        scenes = np.unique(scene)
        va = np.isin(scene, rng.choice(scenes, size=len(scenes) // 10, replace=False))
        print(f"  {regime}: {len(np.unique(ep))} episodes in {len(scenes)} scenes; early-stopping split by scene")
        tests = {"sorting_val": load(tower, "sorting_val", (TEST_FRAME,))}
        if regime == "paired":
            tests["sorting_v1"] = load(tower, "sorting_v1", (TEST_FRAME,))
        for kind in ("linear", "attn"):
            t0 = time.time()
            head, va_acc = train_head(kind, x[~va], y[~va], x[va], y[va])
            tr_acc = evaluate(head, x[~va], y[~va])[0].mean()
            for tname, (xt, yt, ept) in tests.items():
                ok, pred = evaluate(head, xt, yt)
                blocks = per_block(pred, yt.numpy())
                lo, hi = boot_ci(blocks[0], ept, rng)
                print(f"  train {regime:6s} head {kind:6s} train {tr_acc:.0%} val-split {va_acc:.0%} | {tname:11s} perm {ok.mean():.0%}"
                      f"  bridge {blocks[0].mean():.0%} [{lo:.0%}-{hi:.0%}]  cylinder {blocks[1].mean():.0%}  triangle {blocks[2].mean():.0%}"
                      f"  ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "fit"])
    ap.add_argument("--tower", choices=list(TOWERS), required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "extract":
        extract(a.tower)
    else:
        fit(a.tower)


if __name__ == "__main__":
    main()
