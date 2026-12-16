"""Learned color matcher for Toy Blocks Color Sorting: front image -> target bin of every block (exp log 12.22).

Why: end-to-end ACT memorizes the training layouts instead of learning "block color = bin color" (exp log 12.18,
12.21). A probe with one feature per object and one comparator shared by all block-bin pairs reads the assignment on
unseen layouts even from the mean RGB of each object's region (bridge 90% on sorting_val, trained on 100 layouts;
raw/advanced/object_probe.py). This module learns that structure from pixels:

  front image (480 x 640) -> small CNN (stride 4 at half resolution) -> feature map
  -> six fixed region weights (3 block start regions, 3 bin masks; no simulator state) -> one feature per object
  -> shared MLP g, unit length -> s_ij = <g(block_i), g(bin_j)> / tau -> (3 blocks x 3 bins) logits

The block regions are Gaussians at the fitted mean start position of each block in the front image (covariance of
the start spread + BLOCK_PX^2), the bin regions are the fixed bin masks; both come from the Visual-CST model file
(scripts/advanced/visual_sorting_target_model.npz) and are stored as buffers. Everything after the regions is learned.

``soft_target`` gives the 9 values that act_cst_v1 reads in observation.state (``sorting_target_state`` order,
block-major); ``hard_target`` the one-hot of the best of the 6 permutations.

Training (``fit``): frames FRAMES of each episode of the training datasets, labels from ``object_color.*``; the
color-permutation augmentation (color_permute.py, training color sets only) recolors every sample; cross-entropy over
bins per block and over blocks per bin; early stopping on 10% of the scenes. Usage (WSL, repo root):
    .venv/bin/python scripts/advanced/color_matcher.py fit --train sorting_v1 --out outputs/matcher/matcher_v1.pt
    .venv/bin/python scripts/advanced/color_matcher.py eval --ckpt outputs/matcher/matcher_v1.pt --test sorting_val
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
PERMS = list(itertools.permutations(range(3)))  # perm[i] = bin of block i
H, W = 480, 640
SCALE = 2  # the CNN sees the image at half resolution
STRIDE = 4  # of the CNN, at that resolution
BLOCK_PX = 10.0
MODEL_FILE = HERE / "visual_sorting_target_model.npz"
FRAMES = tuple(range(10, 101, 10))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def region_weights(model_file: Path = MODEL_FILE) -> np.ndarray:
    """(6, H, W) pixel weights of bridge, cylinder, triangle, bin_1, bin_2, bin_3, each summing to 1."""
    m = np.load(model_file)
    yy, xx = np.mgrid[0:H, 0:W]
    out = []
    for i in range(3):
        ic = np.linalg.inv(np.linalg.inv(m["icov"][i]) + BLOCK_PX**2 * np.eye(2))
        d = np.stack([yy - m["mu"][i][0], xx - m["mu"][i][1]], -1)
        out.append(np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, ic, d)))
    out += [b.astype(float) for b in m["bin_masks"]]
    out = np.stack(out)
    return out / out.sum((1, 2), keepdims=True)


class ColorMatcher(nn.Module):
    def __init__(self, ch: int = 64, emb: int = 64):
        super().__init__()

        def block(i, o, s):
            return [nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU()]

        self.cnn = nn.Sequential(*block(3, 32, 2), *block(32, ch, 2), *block(ch, ch, 1), *block(ch, ch, 1))
        w = torch.tensor(region_weights(), dtype=torch.float32)
        w = F.avg_pool2d(w[None], SCALE * STRIDE)[0]
        self.register_buffer("regions", w / w.sum((1, 2), keepdim=True))  # (6, H / 8, W / 8)
        self.g = nn.Sequential(nn.LayerNorm(ch + 3), nn.Linear(ch + 3, 128), nn.GELU(), nn.Linear(128, emb))
        self.log_tau = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """``img`` (B, 3, 480, 640) in [0, 1], or already at half resolution (240 x 320, see ``downsample``)
        -> (B, 3 blocks, 3 bins) logits."""
        x = img if img.shape[-2] == H // SCALE else self.downsample(img)
        fm = self.cnn(x)
        feats = torch.einsum("bchw,ohw->boc", fm, self.regions)
        rgb = torch.einsum("bchw,ohw->boc", F.avg_pool2d(x, STRIDE), self.regions)  # mean color, a learned-from skip
        z = F.normalize(self.g(torch.cat([feats, rgb], -1)), dim=-1)
        return torch.einsum("bik,bjk->bij", z[:, :3], z[:, 3:]) / self.log_tau.exp()

    @staticmethod
    def downsample(img: torch.Tensor) -> torch.Tensor:
        return F.interpolate(img, scale_factor=1 / SCALE, mode="bilinear", antialias=True, align_corners=False)

    @staticmethod
    def perm_scores(logits: torch.Tensor) -> torch.Tensor:  # (B, 3, 3) -> (B, 6)
        idx = torch.tensor(PERMS, device=logits.device)
        return logits[:, torch.arange(3, device=logits.device)[None, :], idx].sum(-1)

    @classmethod
    def soft_target(cls, logits: torch.Tensor) -> torch.Tensor:
        """(B, 9): P(block i -> bin j) under the softmax over the 6 permutations (a doubly stochastic matrix, so the
        soft target always describes a one-to-one assignment; its argmax matches ``hard_target``)."""
        p = cls.perm_scores(logits).softmax(-1)  # (B, 6)
        onehot = F.one_hot(torch.tensor(PERMS, device=logits.device), 3).float()  # (6, 3 blocks, 3 bins)
        return torch.einsum("bp,pij->bij", p, onehot).flatten(1)

    @classmethod
    def hard_target(cls, logits: torch.Tensor) -> torch.Tensor:  # (B, 9) one-hot of the best permutation
        best = torch.tensor(PERMS, device=logits.device)[cls.perm_scores(logits).argmax(-1)]
        return F.one_hot(best, 3).float().flatten(1)

    @classmethod
    def block_target(cls, logits: torch.Tensor, soft: bool = True) -> torch.Tensor:
        """(B, 9): every block picks its bin on its own (softmax or argmax over the bins), without the one-block-per-bin
        constraint of ``soft_target`` / ``hard_target``; needed when blocks share a color."""
        p = logits.softmax(-1) if soft else F.one_hot(logits.argmax(-1), 3).float()
        return p.flatten(1)


# --- Toy Blocks Color Matching (group proposal setting): every block on its own ---

# Front camera of toy_blocks_color_matching_env_cfg.py: eye, target, focal length in pixels.
CM_EYE, CM_TARGET, CM_FOCAL = (3.3, 2.30, 1.25), (3.3, 0.80, 0.47), 80 / 38.11 * W
CM_TABLE_Z = 0.364
CM_BLOCK_XY = {"bridge": (3.43, 0.93), "cylinder": (3.30, 0.93), "triangle": (3.17, 0.93)}
CM_BIN_XY = {"bin_1": (3.47, 0.70), "bin_2": (3.30, 0.70), "bin_3": (3.13, 0.70)}


def project(points: np.ndarray) -> np.ndarray:
    """World points (N, 3) -> (N, 2) pixels (x, y) of the Color Matching front camera (it looks along -y)."""
    eye, target = np.array(CM_EYE), np.array(CM_TARGET)
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.array([-1.0, 0.0, 0.0])
    up = np.cross(right, fwd)
    d = np.asarray(points, float) - eye
    z = d @ fwd
    return np.stack([W / 2 + CM_FOCAL * (d @ right) / z, H / 2 - CM_FOCAL * (d @ up) / z], -1)


def matching_windows() -> np.ndarray:
    """(6, H, W) 0/1 windows of the three blocks and the three boxes in the front image, from the scene geometry.

    Block window: every pixel a block's center can have over its start range (+-5.5 cm, up to 5 cm high), without the
    box pixels. Box window: the opening (rim rectangle), which the blocks in front of the boxes never cover."""
    from PIL import Image, ImageDraw

    def fill(points):
        im = Image.new("L", (W, H))
        px = project(np.array(points))
        c = px.mean(0)
        hull = sorted(px.tolist(), key=lambda p: np.arctan2(p[1] - c[1], p[0] - c[0]))
        ImageDraw.Draw(im).polygon([tuple(p) for p in hull], fill=1)
        return np.asarray(im, dtype=np.float32)

    rim, front = [], []
    for x, y in CM_BIN_XY.values():
        z = CM_TABLE_Z + 0.001
        rim.append(fill([(x + i * 0.07, y + j * 0.10, z + 0.08) for i in (-1, 1) for j in (-1, 1)]))
        front.append(fill([(x + i * 0.07, y + 0.10, z + k) for i in (-1, 1) for k in (0.0, 0.08)]))
    boxes = np.clip(np.sum(rim + front, 0), 0, 1)
    blocks = []
    for x, y in CM_BLOCK_XY.values():
        low = fill([(x + i * 0.055, y + j * 0.055, CM_TABLE_Z + 0.02) for i in (-1, 1) for j in (-1, 1)])
        high = fill([(x + i * 0.055, y + j * 0.055, CM_TABLE_Z + 0.05) for i in (-1, 1) for j in (-1, 1)])
        blocks.append(np.clip(low + high, 0, 1) * (1 - boxes))
    return np.stack(blocks + rim)


class BlockMatcher(nn.Module):
    """``ColorMatcher`` for the Color Matching task: every block picks its box on its own.

    Same structure (small CNN -> one feature per object -> shared embedding -> similarity logits), two changes:
    - the object regions are fixed windows from the scene geometry, and inside a window a learned saliency map (softmax
      over the window's pixels) picks the object's pixels;
    - no one-block-per-box constraint anywhere (reading ``block_target``, loss ``block_loss``), so a block cannot be
      assigned by elimination and several blocks can go to one box."""

    def __init__(self, ch: int = 64, emb: int = 64):
        super().__init__()

        def block(i, o, s):
            return [nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU()]

        self.cnn = nn.Sequential(*block(3, 32, 2), *block(32, ch, 2), *block(ch, ch, 1), *block(ch, ch, 1))
        self.saliency = nn.Conv2d(ch, 2, 1)  # one map for blocks, one for boxes
        w = F.avg_pool2d(torch.tensor(matching_windows())[None], SCALE * STRIDE)[0]
        self.register_buffer("log_window", torch.log(w.clamp_min(1e-12)))  # (6, H / 8, W / 8)
        self.g = nn.Sequential(nn.LayerNorm(ch + 3), nn.Linear(ch + 3, 128), nn.GELU(), nn.Linear(128, emb))
        self.log_tau = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))

    downsample = staticmethod(ColorMatcher.downsample)
    block_target = ColorMatcher.block_target
    soft_target = ColorMatcher.block_target

    def attention(self, fm: torch.Tensor) -> torch.Tensor:
        sal = self.saliency(fm)[:, [0, 0, 0, 1, 1, 1]] + self.log_window  # (B, 6, h, w)
        return sal.flatten(2).softmax(-1).view_as(sal)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = img if img.shape[-2] == H // SCALE else self.downsample(img)
        fm = self.cnn(x)
        a = self.attention(fm)
        feats = torch.einsum("bchw,bohw->boc", fm, a)
        rgb = torch.einsum("bchw,bohw->boc", F.avg_pool2d(x, STRIDE), a)
        z = F.normalize(self.g(torch.cat([feats, rgb], -1)), dim=-1)
        return torch.einsum("bik,bjk->bij", z[:, :3], z[:, 3:]) / self.log_tau.exp()


def matcher_from_state(state: dict) -> nn.Module:
    """The matcher class that the weights belong to, loaded."""
    model = BlockMatcher() if "saliency.weight" in state else ColorMatcher()
    model.load_state_dict(state)
    return model


def block_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over the boxes for every block; ``target`` (B, 3) box of each block."""
    return F.cross_entropy(logits.reshape(-1, 3), target.reshape(-1))


def random_recolor(images: list[torch.Tensor], prob: float = 0.8) -> list[torch.Tensor]:
    """Hue rotation by a random angle, random saturation (0.4-1.2) and brightness (0.7-1.15), one draw per sample,
    the same for all its images (each (B, 3, H, W) in [0, 1]). Equal colors stay equal, so the matching task is
    unchanged, but no color keeps its identity."""
    b, dev = images[0].shape[0], images[0].device
    th = torch.rand(b, device=dev) * 2 * np.pi
    sat = 0.4 + 0.8 * torch.rand(b, device=dev)
    val = 0.7 + 0.45 * torch.rand(b, device=dev)
    eye = torch.eye(3, device=dev)
    gray = torch.full((3, 3), 1 / 3, device=dev)
    k = torch.tensor([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]], device=dev) / np.sqrt(3)
    chroma = torch.cos(th)[:, None, None] * (eye - gray) + torch.sin(th)[:, None, None] * k
    m = val[:, None, None] * (gray + sat[:, None, None] * chroma)
    m = torch.where((torch.rand(b, device=dev) < prob)[:, None, None], m, eye)
    return [torch.einsum("bij,bjhw->bihw", m, x).clamp(0, 1) for x in images]


def matching_loss(logits: torch.Tensor, perm_index: torch.Tensor) -> torch.Tensor:
    t = torch.tensor(PERMS, device=logits.device)[perm_index]  # (B, 3) bin of each block
    inv = torch.argsort(t, -1)  # block of each bin
    return F.cross_entropy(logits.reshape(-1, 3), t.reshape(-1)) + F.cross_entropy(
        logits.transpose(1, 2).reshape(-1, 3), inv.reshape(-1))


# --- data, training and evaluation ---


def load_frames(name: str, frames=FRAMES):
    """uint8 front images (N, 3, H, W), episode colors (N, 3) palette indices, perm labels (N,), episodes, frames."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cp = _load("color_permute")
    ds = LeRobotDataset(f"local/{name}", root=f"datasets/local/{name}")
    starts = ds.meta.episodes["dataset_from_index"]
    imgs, colors, perm, ep, fr = [], [], [], [], []
    for e in range(ds.meta.total_episodes):
        for f in frames:
            it = ds[int(starts[e]) + f]
            imgs.append((it["observation.images.front"] * 255).round().to(torch.uint8))
            c = cp.label_colors(np.stack([it[f"object_color.{k}"].numpy() for k in BLOCKS + BINS])).tolist()
            colors.append(c[:3])
            perm.append(PERMS.index(tuple(c[3:].index(c[i]) for i in range(3))))
            ep.append(e)
            fr.append(f)
    return torch.stack(imgs), torch.tensor(colors), torch.tensor(perm), np.array(ep), np.array(fr)


class Augmented(torch.utils.data.Dataset):
    def __init__(self, imgs, colors, perm, keep: float):
        self.imgs, self.colors, self.perm = imgs, colors, perm
        self.permuter = _load("color_permute").ColorPermuter(keep_original=keep)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i].float() / 255
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
        (img,), _ = self.permuter([img], self.colors[i].tolist(), rng)
        return img, self.perm[i]


@torch.no_grad()
def predict(model, imgs, device, batch=32):
    model.eval()
    out = [model(imgs[i : i + batch].to(device).float() / 255).cpu() for i in range(0, len(imgs), batch)]
    return torch.cat(out)


def report(tag, logits, perm, ep):
    pred = torch.tensor(PERMS)[ColorMatcher.perm_scores(logits).argmax(-1)]
    truth = torch.tensor(PERMS)[perm]
    ok = (pred == truth).numpy()
    rng = np.random.default_rng(0)
    eps = np.unique(ep)
    by = np.array([ok[ep == e, 0].mean() for e in eps])
    bs = [by[rng.integers(0, len(eps), len(eps))].mean() for _ in range(2000)]
    print(f"  {tag}: perm {ok.all(1).mean():.1%}  bridge {ok[:, 0].mean():.1%} [{np.percentile(bs, 2.5):.0%}-"
          f"{np.percentile(bs, 97.5):.0%}]  cylinder {ok[:, 1].mean():.1%}  triangle {ok[:, 2].mean():.1%}  (n {len(ok)})", flush=True)
    return ok.all(1).mean()


def fit(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    st = _load("visual_sorting_target")  # noqa: F841 (keeps the module importable check close to the model file)
    parts = [load_frames(n) for n in args.train]
    imgs = torch.cat([p[0] for p in parts]); colors = torch.cat([p[1] for p in parts]); perm = torch.cat([p[2] for p in parts])
    tp = _load_tower_probe()
    scene = np.concatenate([tp.scene_ids(n)[p[3]] + 100000 * i for i, (n, p) in enumerate(zip(args.train, parts))])
    rng = np.random.default_rng(args.seed)
    scenes = np.unique(scene)
    va = np.isin(scene, rng.choice(scenes, size=max(1, len(scenes) // 10), replace=False))
    print(f"train {args.train}: {len(imgs)} frames, {len(scenes)} scenes ({va.sum()} frames held out for early stopping)", flush=True)
    tests = {n: load_frames(n, (15,)) for n in args.test}
    tr = torch.from_numpy(~va)
    loader = torch.utils.data.DataLoader(Augmented(imgs[tr], colors[tr], perm[tr], args.keep), batch_size=args.batch,
                                         shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=True)
    model = ColorMatcher().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best, bad = -1.0, 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in loader:
            loss = matching_loss(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item(); n += 1
        sched.step()
        lv = predict(model, imgs[torch.from_numpy(va)], device)
        acc = (ColorMatcher.perm_scores(lv).argmax(-1) == perm[torch.from_numpy(va)]).float().mean().item()
        print(f"epoch {epoch:3d} loss {tot / n:.4f} val-split perm {acc:.1%} tau {model.log_tau.exp().item():.3f} ({time.time() - t0:.0f} s)", flush=True)
        if acc >= best:  # ties keep the later epoch (lower training loss)
            bad = 0 if acc > best else bad + 1
            best = acc
            torch.save({"state_dict": model.state_dict(), "train": args.train, "epoch": epoch, "val_perm": acc}, args.out)
        else:
            bad += 1
            if bad >= args.patience:
                break
    ck = torch.load(args.out, map_location=device)
    model.load_state_dict(ck["state_dict"])
    print(f"best epoch {ck['epoch']} val-split perm {ck['val_perm']:.1%}; saved {args.out}")
    for n, (ti, _, tpm, tep, _) in tests.items():
        report(f"{n} frame 15", predict(model, ti, device), tpm, tep)


def _load_tower_probe():
    spec = importlib.util.spec_from_file_location("tower_probe", HERE.parents[1] / "notes/act/raw/advanced/tower_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(args):
    device = torch.device(args.device)
    model = ColorMatcher().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["state_dict"])
    for n in args.test:
        ti, _, tpm, tep, tfr = load_frames(n, tuple(args.frames))
        lo = predict(model, ti, device)
        for f in args.frames:
            s = tfr == f
            report(f"{n} frame {f}", lo[torch.from_numpy(s)], tpm[torch.from_numpy(s)], tep[s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--train", nargs="+", default=["sorting_v1"])
    ap.add_argument("--test", nargs="+", default=["sorting_val", "sorting_paired_test", "sorting_paired_v1"])
    ap.add_argument("--out", default="outputs/matcher/matcher_v1.pt")
    ap.add_argument("--ckpt", default="outputs/matcher/matcher_v1.pt")
    ap.add_argument("--frames", type=int, nargs="+", default=[5, 10, 15, 30, 60])
    ap.add_argument("--keep", type=float, default=0.2, help="fraction of samples that keep the original colors")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    fit(args) if args.cmd == "fit" else evaluate(args)


if __name__ == "__main__":
    main()
