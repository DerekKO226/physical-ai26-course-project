"""Per-object color probe (P1) and shared matching probe (P2) on frozen vision features (CPU; exp log 12.22).

Question (codex review 12-16b, raw/advanced/codex_review_1216b.md section 2.2): tower_probe.py (P3) mixes color
reading with matching. Here each of the six objects (3 blocks, 3 bins) gets its own feature by pooling the frozen
feature map over a fixed image region, using no simulator state:
  - bins: the fixed bin pixel masks of the Visual-CST model (scripts/advanced/visual_sorting_target_model.npz);
  - blocks: a Gaussian at the fitted mean start position of each block in the front image, covariance = fitted
    covariance of the block centroid + (BLOCK_PX)^2 I (blocks start within a few cm of fixed spots).
Probes:
  P1: one logistic regression per object slot, ROI feature -> 6 colors. Does the tower keep each object's color?
  P2: shared projection g (MLP) on all six ROI features, s_ij = cos(g(block_i), g(bin_j)) / tau, cross-entropy over
      bins per block and over blocks per bin; prediction = best of the 6 permutations. Can a shared comparator pick
      the bin on unseen layouts? Bridge accuracy is the cleanest (chance 33%).
"rgb" is a pseudo tower: the ROI-weighted mean pixel color (3 values), to check the ROIs themselves.
Train: sorting_paired_v1 (as csp / aux2) or paired + sorting_v1, frames TRAIN_FRAMES; early stopping on 10% of the
scenes. Test: sorting_val (40 episodes, never trained on) at frame 15, and sorting_v1 for the paired train set.

usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/object_probe.py extract --tower dinov2_s
       CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/object_probe.py fit --tower dinov2_s
cache: outputs/latent/objprobe/<tower>/<dataset>.npz
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tower_probe import TOWERS, scene_ids  # noqa: E402

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
OBJECTS = BLOCKS + BINS
PALETTE = {
    "red": (0.75, 0.04, 0.04), "yellow": (0.85, 0.65, 0.02), "green": (0.05, 0.50, 0.06),
    "cyan": (0.02, 0.55, 0.60), "blue": (0.04, 0.12, 0.80), "purple": (0.42, 0.06, 0.62),
}
PERMS = list(itertools.permutations(range(3)))
TRAIN_FRAMES = (15, 25, 35)
TEST_FRAME = 15
DATASETS = {"sorting_paired_v1": TRAIN_FRAMES, "sorting_v1": TRAIN_FRAMES, "sorting_val": (TEST_FRAME,)}
MODEL = "scripts/advanced/visual_sorting_target_model.npz"
CACHE = Path("outputs/latent/objprobe")
BLOCK_PX = 10.0
H, W = 480, 640
# feature maps at about native resolution: (name, input size); resnet18 gives layer3 (stride 16) and layer4 (32)
SIZES = {"resnet18": (480, 640), "dinov2_s": (476, 644), "siglip_b": (480, 640)}


def roi_weights():
    """(6, H, W) pixel weights, each summing to 1."""
    m = np.load(MODEL)
    yy, xx = np.mgrid[0:H, 0:W]
    out = []
    for i in range(3):
        cov = np.linalg.inv(m["icov"][i]) + BLOCK_PX**2 * np.eye(2)
        ic = np.linalg.inv(cov)
        d = np.stack([yy - m["mu"][i][0], xx - m["mu"][i][1]], -1)
        out.append(np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, ic, d)))
    out += [b.astype(float) for b in m["bin_masks"]]
    out = np.stack(out)
    return out / out.sum((1, 2), keepdims=True)


class Extractor(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "rgb":
            return
        src, _, mean, std = TOWERS[name]
        self.size = SIZES[name]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        if name == "resnet18":
            import torchvision
            from torchvision.models._utils import IntermediateLayerGetter

            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.net = IntermediateLayerGetter(m, return_layers={"layer3": "l3", "layer4": "l4"})
        elif name.startswith("dinov2"):
            from transformers import AutoModel

            self.net = AutoModel.from_pretrained(src)
        else:
            from transformers import SiglipVisionModel

            self.net = SiglipVisionModel.from_pretrained(src)
        self.eval()

    @torch.no_grad()
    def forward(self, img, w):  # img (B, 3, H, W) in [0, 1]; w (6, H, W) -> {key: (B, 6, D)}
        if self.name == "rgb":
            return {"rgb": torch.einsum("bchw,ohw->boc", img, w)}
        x = F.interpolate(img, size=self.size, mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.name == "resnet18":
            fms = self.net(x)
        else:
            p = 14 if self.name.startswith("dinov2") else 16
            if self.name.startswith("dinov2"):
                h = self.net(pixel_values=x).last_hidden_state[:, 1:]
            else:
                h = self.net(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
            gh, gw = self.size[0] // p, self.size[1] // p
            fms = {"last": h.transpose(1, 2).reshape(len(x), -1, gh, gw)}
        out = {}
        for k, fm in fms.items():
            wd = F.adaptive_avg_pool2d(w[None], fm.shape[-2:])[0]  # area-average the pixel weights onto the grid
            wd = wd / wd.sum((1, 2), keepdim=True)
            out[k] = torch.einsum("bdhw,ohw->bod", fm, wd)
        return out


def colors_of(item):
    pal = np.array(list(PALETTE.values()))
    return [int(np.abs(item[f"object_color.{k}"].numpy() - pal).max(-1).argmin()) for k in OBJECTS]


def extract(tower, batch=8):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ex = Extractor(tower)
    w = torch.tensor(roi_weights()).float()
    out_dir = CACHE / tower
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in DATASETS.items():
        out = out_dir / f"{name}.npz"
        if out.exists():
            print(f"{out} exists, skip", flush=True)
            continue
        ds = LeRobotDataset(f"local/{name}", root=f"datasets/local/{name}")
        starts = ds.meta.episodes["dataset_from_index"]
        samples = [(e, f) for e in range(ds.meta.total_episodes) for f in frames]
        feats, col, ep, fr = {}, [], [], []
        t0 = time.time()
        for s in range(0, len(samples), batch):
            chunk = samples[s : s + batch]
            items = [ds[int(starts[e]) + f] for e, f in chunk]
            img = torch.stack([it["observation.images.front"] for it in items]).float()
            for k, v in ex(img, w).items():
                feats.setdefault(k, []).append(v.half().numpy() if tower != "rgb" else v.numpy())
            col += [colors_of(it) for it in items]
            ep += [e for e, _ in chunk]
            fr += [f for _, f in chunk]
            if s // batch % 25 == 0:
                print(f"  {tower} {name}: {s + len(chunk)}/{len(samples)} ({time.time() - t0:.0f} s)", flush=True)
        np.savez(out, **{f"f_{k}": np.concatenate(v) for k, v in feats.items()},
                 colors=np.array(col), ep=np.array(ep), frame=np.array(fr))
        print(f"wrote {out}", flush=True)


def load(tower, name, frames=None):
    d = np.load(CACHE / tower / f"{name}.npz")
    sel = np.ones(len(d["ep"]), bool) if frames is None else np.isin(d["frame"], frames)
    feats = {k[2:]: torch.tensor(d[k][sel]).float() for k in d.files if k.startswith("f_")}
    return feats, torch.tensor(d["colors"][sel]), d["ep"][sel]


def perm_label(colors):  # colors (N, 6) -> (N,) index into PERMS: bin of each block
    c = colors.numpy()
    return torch.tensor([PERMS.index(tuple(int(np.nonzero(r[3:] == r[i])[0][0]) for i in range(3))) for r in c])


class Matcher(nn.Module):
    def __init__(self, d, h=128, k=64):
        super().__init__()
        self.g = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, k))
        self.log_tau = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))

    def forward(self, x):  # (B, 6, D) -> (B, 3 blocks, 3 bins) logits
        z = F.normalize(self.g(x), dim=-1)
        return torch.einsum("bik,bjk->bij", z[:, :3], z[:, 3:]) / self.log_tau.exp()


def perm_scores(logits):  # (B, 3, 3) -> (B, 6) total logit of each permutation
    idx = torch.tensor(PERMS)
    return logits[:, torch.arange(3)[None, :], idx].sum(-1)


def train_loop(model, loss_fn, score_fn, xtr, ytr, xva, yva, lr, epochs=200, patience=30, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(xtr)).split(64):
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = score_fn(model(xva), yva)
        if acc > best:
            best, best_state, bad = acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def boot_ci(ok, ep, rng, n=2000):
    eps = np.unique(ep)
    by = np.array([ok[ep == e].mean() for e in eps])
    bs = [by[rng.integers(0, len(eps), len(eps))].mean() for _ in range(n)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fit(tower):
    rng = np.random.default_rng(0)
    regimes = {"paired": ["sorting_paired_v1"], "all": ["sorting_paired_v1", "sorting_v1"]}
    keys = list(load(tower, "sorting_val")[0])
    print(f"=== object probe, tower {tower}, features {keys}, train frames {TRAIN_FRAMES}, test frame {TEST_FRAME}")
    print("    P1: per-object 6-color logistic regression (chance 17%); P2: shared matcher, bridge chance 33%, perm 17%")
    for key in keys:
        for regime, names in regimes.items():
            parts = [load(tower, nm) for nm in names]
            x = torch.cat([p[0][key] for p in parts]); col = torch.cat([p[1] for p in parts])
            ep = np.concatenate([p[2] for p in parts])
            scene = np.concatenate([scene_ids(nm)[p[2]] + 100000 * i for i, (nm, p) in enumerate(zip(names, parts))])
            scenes = np.unique(scene)
            va = np.isin(scene, rng.choice(scenes, size=len(scenes) // 10, replace=False))
            tests = {"sorting_val": load(tower, "sorting_val", (TEST_FRAME,))}
            if regime == "paired":
                tests["sorting_v1"] = load(tower, "sorting_v1", (TEST_FRAME,))
            mean, std = x[~va].mean((0, 1)), x[~va].std((0, 1)) + 1e-6
            norm = lambda t: (t - mean) / std  # noqa: E731
            xn = norm(x)
            # P1: one linear classifier per object slot
            t0 = time.time()
            p1 = []
            for o in range(6):
                lin = nn.Linear(x.shape[-1], len(PALETTE))
                lin, _ = train_loop(lin, F.cross_entropy, lambda lo, y: (lo.argmax(-1) == y).float().mean().item(),
                                    xn[~va][:, o], col[~va][:, o], xn[va][:, o], col[va][:, o], lr=1e-2, epochs=100)
                p1.append(lin)
            for tname, (ft, ct, _) in tests.items():
                with torch.no_grad():
                    acc = [(p1[o](norm(ft[key])[:, o]).argmax(-1) == ct[:, o]).float().mean().item() for o in range(6)]
                print(f"  {key:5s} {regime:6s} P1 {tname:11s} " + "  ".join(f"{OBJECTS[o]} {a:.0%}" for o, a in enumerate(acc))
                      + f"  ({time.time() - t0:.0f} s)", flush=True)
            # P2: shared matcher
            t0 = time.time()
            y = perm_label(col)
            tgt = torch.tensor(PERMS)[y]  # (N, 3) bin of each block

            def loss_fn(lo, yy):
                t = torch.tensor(PERMS)[yy]
                inv = torch.argsort(t, -1)  # block of each bin
                return F.cross_entropy(lo.reshape(-1, 3), t.reshape(-1)) + F.cross_entropy(
                    lo.transpose(1, 2).reshape(-1, 3), inv.reshape(-1))

            score = lambda lo, yy: (perm_scores(lo).argmax(-1) == yy).float().mean().item()  # noqa: E731
            m, va_acc = train_loop(Matcher(x.shape[-1]), loss_fn, score, xn[~va], y[~va], xn[va], y[va], lr=1e-3)
            with torch.no_grad():
                tr_acc = score(m(xn[~va]), y[~va])
            for tname, (ft, ct, ept) in tests.items():
                yt = perm_label(ct)
                with torch.no_grad():
                    pred = perm_scores(m(norm(ft[key]))).argmax(-1)
                pt, tt = torch.tensor(PERMS)[pred].numpy(), torch.tensor(PERMS)[yt].numpy()
                ok = pt == tt
                lo, hi = boot_ci(ok[:, 0], ept, rng)
                print(f"  {key:5s} {regime:6s} P2 {tname:11s} train {tr_acc:.0%} val-split {va_acc:.0%} | perm {(ok.all(1)).mean():.0%}"
                      f"  bridge {ok[:, 0].mean():.0%} [{lo:.0%}-{hi:.0%}]  cylinder {ok[:, 1].mean():.0%}  triangle {ok[:, 2].mean():.0%}"
                      f"  ({time.time() - t0:.0f} s)", flush=True)
            del tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "fit"])
    ap.add_argument("--tower", choices=["rgb"] + list(TOWERS), required=True)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "extract":
        extract(a.tower)
    else:
        fit(a.tower)


if __name__ == "__main__":
    main()
