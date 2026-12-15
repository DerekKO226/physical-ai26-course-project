"""Color-permutation augmentation for Toy Blocks Color Sorting (exp log 12.20).

The task is invariant to renaming colors: if every block and every bin color is replaced through the same bijection,
the matching (and so every action) stays the same. Paired demonstrations still allow the shortcut "recognize the
layout, then look at one bin's absolute color"; drawing a fresh color assignment for every training sample removes
it, so the policy can only pick the bin by comparing the block's color with the bins' colors.

For one sample (front + wrist images of the same frame) with the episode's color set S (three palette colors, from
``object_color.*``), a training color set T is drawn (``sorting.TRAIN_COLOR_SETS`` only, so the held-out
combinations stay unseen) with a random bijection sigma: S -> T. Every pixel of both cameras whose saturation is high
and whose hue is near one of the three colors of S is recolored: with r_c the rendered reference RGB of color c
(median of bin pixels in the recordings), the pixel p is split into s * r_c (s = projection of p on r_c) plus a
residual (white highlights, gray shading), and becomes s * r_sigma(c) + residual. A soft weight on saturation keeps
the low-saturation wooden table unchanged and blends antialiased edges.

Usage: ``ColorPermuter()(images, colors, rng)``; ``preview`` writes before / after images for checking.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

COLORS = ("red", "yellow", "green", "cyan", "blue", "purple")  # sorting.PALETTE order
PALETTE = np.array([  # sorting.PALETTE (material diffuse, linear), only to name label colors
    (0.75, 0.04, 0.04), (0.85, 0.65, 0.02), (0.05, 0.50, 0.06), (0.02, 0.55, 0.60), (0.04, 0.12, 0.80), (0.42, 0.06, 0.62),
])
# rendered RGB of each color in [0, 1] (median of bin pixels, front camera, sorting_paired_v1 frame 15, 20 episodes)
REFERENCE = np.array([
    (0.795, 0.131, 0.104), (0.800, 0.685, 0.057), (0.228, 0.691, 0.165),
    (0.116, 0.676, 0.648), (0.159, 0.286, 0.711), (0.634, 0.166, 0.628),
])
HELDOUT = ({"red", "yellow", "cyan"}, {"red", "blue", "purple"}, {"yellow", "green", "purple"}, {"green", "cyan", "blue"})
TRAIN_SETS = [s for s in itertools.combinations(range(6), 3) if {COLORS[i] for i in s} not in HELDOUT]
# Saturation ramp (weight 0 below LO, 1 above HI). The wooden table has hue 20-50 deg and saturation up to about 0.55,
# so red (2 deg) and yellow (52 deg) need the strict ramp; green / cyan / blue / purple are far from the table hue and
# take the loose one, which also recolors their pale highlights (sat 0.3-0.6). exp log 12.20.
SAT_STRICT = (0.55, 0.70)
SAT_LOOSE = (0.25, 0.40)
NEAR_TABLE = (0, 1)  # red, yellow
MIN_VALUE = 0.12  # darker pixels have unstable saturation (black robot parts)
MAX_HUE_DIFF = np.radians(20)


def label_colors(rgb: np.ndarray) -> np.ndarray:
    """``object_color.*`` values (..., 3) -> palette indices."""
    return np.abs(rgb[..., None, :] - PALETTE).max(-1).argmin(-1)


def _hue(x: torch.Tensor) -> torch.Tensor:  # (3, H, W) -> (H, W) rad, same formula as visual_sorting_target.hue
    r, g, b = x[0], x[1], x[2]
    return torch.atan2(np.sqrt(3) * (g - b), 2 * r - g - b)


def _sat(x: torch.Tensor) -> torch.Tensor:
    mx = x.max(0).values
    return (mx - x.min(0).values) / (mx + 1e-6)


REF_HUE = _hue(torch.tensor(REFERENCE.T[:, :, None], dtype=torch.float32))[:, 0]  # (6,)


class ColorPermuter:
    def __init__(self, keep_original: float = 0.2):
        self.keep_original = keep_original
        self.ref = torch.tensor(REFERENCE, dtype=torch.float32)

    def draw(self, src: list[int], rng: np.random.Generator) -> dict[int, int] | None:
        """A random bijection from the episode's colors to a training color set; None keeps the original."""
        if rng.random() < self.keep_original:
            return None
        dst = list(TRAIN_SETS[rng.integers(len(TRAIN_SETS))])
        rng.shuffle(dst)
        return dict(zip(src, dst))

    def apply(self, img: torch.Tensor, mapping: dict[int, int]) -> torch.Tensor:
        """``img`` (3, H, W) float in [0, 1]. Only pixels that pass the loose saturation / brightness test are touched."""
        src = list(mapping)
        mx = img.max(0).values
        sat = (mx - img.min(0).values) / (mx + 1e-6)
        idx = ((sat > SAT_LOOSE[0]) & (mx > MIN_VALUE)).flatten().nonzero().squeeze(1)
        px = img.reshape(3, -1)[:, idx]  # (3, N)
        h = torch.atan2(np.sqrt(3) * (px[1] - px[2]), 2 * px[0] - px[1] - px[2])
        d = torch.remainder(h[None] - REF_HUE[src][:, None] + np.pi, 2 * np.pi) - np.pi  # (3 colors, N)
        dist, k = d.abs().min(0)
        strict = torch.tensor([c in NEAR_TABLE for c in src])[k]
        lo = torch.where(strict, SAT_STRICT[0], SAT_LOOSE[0])
        hi = torch.where(strict, SAT_STRICT[1], SAT_LOOSE[1])
        w = ((sat.flatten()[idx] - lo) / (hi - lo)).clamp(0, 1) * (dist < MAX_HUE_DIFF)
        on = w > 0
        idx, w, k, px = idx[on], w[on], k[on], px[:, on]
        ref = self.ref.T  # (3, 6)
        r_src = ref[:, src][:, k]
        r_dst = ref[:, [mapping[c] for c in src]][:, k]
        s = (px * r_src).sum(0) / (r_src * r_src).sum(0)
        new = (px + s * (r_dst - r_src)).clamp(0, 1)
        out = img.reshape(3, -1).clone()
        out[:, idx] = px + w * (new - px)
        return out.reshape(img.shape)

    def __call__(self, images: list[torch.Tensor], colors: list[int], rng: np.random.Generator):
        """Same mapping for all cameras of one sample. ``colors``: palette indices of the episode's three colors."""
        mapping = self.draw(sorted(set(colors)), rng)
        if mapping is None:
            return images, None
        return [self.apply(im, mapping) for im in images], mapping


def preview(out_dir: str, dataset: str = "sorting_paired_v1", episodes=(0, 37), frames=(15, 1300), seed: int = 0):
    from pathlib import Path

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    ds = LeRobotDataset(f"local/{dataset}", root=f"datasets/local/{dataset}")
    rng = np.random.default_rng(seed)
    perm = ColorPermuter(keep_original=0.0)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for e in episodes:
        for f in frames:
            it = ds[int(ds.meta.episodes[e]["dataset_from_index"]) + f]
            colors = label_colors(np.stack([it[f"object_color.{k}"].numpy() for k in ("bridge", "cylinder", "triangle")])).tolist()
            imgs = [it["observation.images.front"], it["observation.images.wrist"]]
            out, mapping = perm(imgs, colors, rng)
            sat_mask = [(o - i).abs().sum(0, keepdim=True).gt(0.02).float().expand(3, -1, -1) for i, o in zip(imgs, out)]
            rows = [torch.cat(imgs, 2), torch.cat(out, 2), torch.cat(sat_mask, 2)]
            grid = (torch.cat(rows, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            name = "_".join(f"{COLORS[a]}-{COLORS[b]}" for a, b in mapping.items())
            Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(f"{out_dir}/ep{e}_f{f}_{name}.png")
            print(f"ep {e} frame {f}: {[COLORS[c] for c in colors]} -> {name}")


if __name__ == "__main__":
    import sys

    preview(sys.argv[1] if len(sys.argv) > 1 else "outputs/color_permute_preview")
