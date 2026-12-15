"""Visual-CST: read the color assignment of Toy Blocks Color Sorting from the front camera, for act_cst_v1.

act_cst_v1 gets each block's target bin as a 9-value one-hot in observation.state (P2,
``scripts/advanced/add_sorting_target_state.py``); with the true values it sorts 50/50 (experiment_log 12.14). This
module replaces the true values with ones read from the RGB image, so the policy sees only the cameras and the joints.
It is a separate, hand-built vision step in front of ACT (report it as modular vision + ACT, not as end-to-end ACT).

Method (front camera, 480 x 640, the bins are fixed and the blocks start within a few cm of fixed spots):
- pixel color: hue, nearest of the six palette hues (circular); the hue centers are fitted on bin pixels;
- bins: each bin has a fixed pixel mask; its color is the most common pixel color in the mask;
- blocks: the block colors are the three bin colors in some order. In the block area, pixels with saturation > 0.4
  (the wooden table stays below 0.34) and a hue within 25 degrees of one of the three bin colors are grouped by color;
  each color with at least 15 pixels gets its centroid. The order with the smallest sum of Mahalanobis distances
  between each block's fitted pixel position and the centroid of its color wins; a color without pixels (the
  triangle is often hidden behind another block from this view) costs ``MISS_COST``, so it takes the block left over.

``fit`` builds the model file (bin masks, hue centers, block position means and inverse covariances) from recorded
datasets with ``object_color.*`` labels; ``evaluate`` checks it on other datasets.

Usage (WSL, repo root, CPU):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/advanced/visual_sorting_target.py fit \
        --fit sorting_v1 --test sorting_val sorting_paired_v1 --out scripts/advanced/visual_sorting_target_model.npz
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
PALETTE = {  # sorting.PALETTE (linear RGB of the material), only to name the colors of the labels
    "red": (0.75, 0.04, 0.04),
    "yellow": (0.85, 0.65, 0.02),
    "green": (0.05, 0.50, 0.06),
    "cyan": (0.02, 0.55, 0.60),
    "blue": (0.04, 0.12, 0.80),
    "purple": (0.42, 0.06, 0.62),
}
COLORS = tuple(PALETTE)
BLOCK_BOX = (250, 345, 190, 355)  # y0, y1, x0, x1 of the block area in the front image
SATURATION = 0.4
MAX_HUE_DIFF = np.radians(25)
MIN_PIXELS = 15
MISS_COST = 9.0
FRAME = 15  # frame of each recorded episode used to fit (recordings have stale frames before about 10)


def hue(px: np.ndarray) -> np.ndarray:
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    return np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)


def saturation(px: np.ndarray) -> np.ndarray:
    mx = px.max(-1)
    return (mx - px.min(-1)) / (mx + 1e-6)


class VisualSortingModel:
    def __init__(self, path: str):
        m = np.load(path)
        self.bin_masks = m["bin_masks"]  # (3, H, W) bool
        self.hue_centers = m["hue_centers"]  # (6,) rad, COLORS order
        self.mu = m["mu"]  # (3 blocks, 2) pixel (y, x)
        self.icov = m["icov"]  # (3 blocks, 2, 2)

    def _classify(self, px: np.ndarray, allowed: list[int]) -> tuple[np.ndarray, np.ndarray]:
        d = np.abs(np.angle(np.exp(1j * (hue(px)[..., None] - self.hue_centers[allowed]))))
        return np.asarray(allowed)[d.argmin(-1)], d.min(-1)

    def bin_colors(self, img: np.ndarray) -> list[int]:
        return [
            int(np.bincount(self._classify(img[m], list(range(len(COLORS))))[0], minlength=len(COLORS)).argmax())
            for m in self.bin_masks
        ]

    def block_centroids(self, img: np.ndarray, bin_colors: list[int]) -> dict[int, np.ndarray | None]:
        y0, y1, x0, x1 = BLOCK_BOX
        sub = img[y0:y1, x0:x1]
        mask = saturation(sub) > SATURATION
        ys, xs = np.nonzero(mask)
        cls, dist = self._classify(sub[mask], bin_colors)
        out = {}
        for c in bin_colors:
            sel = (cls == c) & (dist < MAX_HUE_DIFF)
            out[c] = np.array([ys[sel].mean() + y0, xs[sel].mean() + x0]) if sel.sum() >= MIN_PIXELS else None
        return out

    def detect(self, img: np.ndarray) -> tuple[list[int], list[int]]:
        """``img`` (H, W, 3) RGB, in [0, 1] or in [0, 255]: (block colors, bin colors) as ``COLORS`` indices."""
        img = np.asarray(img, dtype=np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        bins = self.bin_colors(img)
        if len(set(bins)) != len(BINS):  # no valid reading (see assignment_of); callers must not use the blocks
            return bins, bins
        cen = self.block_centroids(img, bins)

        def cost(order):
            total = 0.0
            for i, c in enumerate(order):
                if cen[c] is None:
                    total += MISS_COST
                else:
                    d = cen[c] - self.mu[i]
                    total += float(d @ self.icov[i] @ d)
            return total

        return list(min(itertools.permutations(bins), key=cost)), bins

    @staticmethod
    def assignment_of(blocks: list[int], bins: list[int]) -> tuple[int, int, int] | None:
        """Each block's bin index (``BINS`` order) from a ``detect`` result, or None (abstain) when the bins were read
        as a repeated color: then ``detect`` has no valid reading (exp log 12.22: right after a reset the renderer
        blends the previous episode's colors for a few steps, e.g. red + green reads as yellow)."""
        if len(set(bins)) != len(BINS):
            return None
        return tuple(bins.index(c) for c in blocks)

    def assignment(self, img: np.ndarray) -> tuple[int, int, int] | None:
        return self.assignment_of(*self.detect(img))

    def target_bins(self, img: np.ndarray) -> list[int] | None:
        """Each block's target bin index (``BINS`` order); None when the bins repeat a color."""
        a = self.assignment(img)
        return None if a is None else list(a)


# --- fitting and offline evaluation (CPU) ---


def _labels(colors: np.ndarray) -> np.ndarray:
    pal = np.array(list(PALETTE.values()))
    return np.abs(colors[..., None, :] - pal).max(-1).argmin(-1)


def load_frames(name: str, frame: int = FRAME):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{name}", root=f"datasets/local/{name}")
    imgs, labels = [], []
    for e in range(ds.meta.total_episodes):
        item = ds[int(ds.meta.episodes[e]["dataset_from_index"]) + frame]
        imgs.append(item["observation.images.front"].permute(1, 2, 0).numpy().astype(np.float32))
        labels.append(_labels(np.stack([item[f"object_color.{k}"].numpy() for k in BLOCKS + BINS])))
    return np.stack(imgs), np.stack(labels)


def fit(img: np.ndarray, lab: np.ndarray, out: str) -> None:
    n = len(img)
    sat = saturation(img) > 0.6
    ang = hue(img)
    # bin masks: pixels whose hue stays consistent within every group of episodes with the same bin color
    y0, y1, x0, x1 = 230, 380, 390, 540
    z = (np.exp(1j * ang) * sat)[:, y0:y1, x0:x1]
    s = sat[:, y0:y1, x0:x1]
    score = np.zeros((len(BINS),) + z.shape[1:])
    for k in range(len(BINS)):
        num = 0
        for c in range(len(COLORS)):
            sel = lab[:, len(BLOCKS) + k] == c
            num = num + np.abs(z[sel].sum(0))
        score[k] = num / np.maximum(s.sum(0), 1)
    masks = np.zeros((len(BINS),) + img.shape[1:3], bool)
    for k in range(len(BINS)):
        masks[k, y0:y1, x0:x1] = (score.argmax(0) == k) & (score.max(0) > 0.97) & (s.mean(0) > 0.95)
    centers = np.zeros(len(COLORS))
    for c in range(len(COLORS)):
        zs = [np.exp(1j * ang[lab[:, len(BLOCKS) + k] == c][:, masks[k]]).ravel() for k in range(len(BINS))]
        centers[c] = np.angle(np.concatenate(zs).mean())
    tmp = {"bin_masks": masks, "hue_centers": centers, "mu": np.zeros((3, 2)), "icov": np.tile(np.eye(2), (3, 1, 1))}
    np.savez_compressed(out, **tmp)
    model = VisualSortingModel(out)
    pts = [[], [], []]
    for e in range(n):
        cen = model.block_centroids(img[e], [int(c) for c in lab[e, len(BLOCKS):]])
        for i in range(len(BLOCKS)):
            if cen[lab[e, i]] is not None:
                pts[i].append(cen[lab[e, i]])
    mu = np.array([np.mean(p, 0) for p in pts])
    icov = np.array([np.linalg.inv(np.cov(np.array(p).T)) for p in pts])
    np.savez_compressed(out, bin_masks=masks, hue_centers=centers, mu=mu, icov=icov)
    print(f"fit on {n} episodes: bin mask pixels {masks.sum((1, 2)).tolist()}, hue centers (deg) "
          f"{dict(zip(COLORS, (np.degrees(centers) % 360).round(0).tolist()))}, block mean (y, x) {mu.round(1).tolist()}, "
          f"visible fraction {[round(len(p) / n, 2) for p in pts]}")


def evaluate(model: VisualSortingModel, img: np.ndarray, lab: np.ndarray) -> tuple[int, int, int, list[int]]:
    ok_bins = ok_all = 0
    wrong = []
    for e in range(len(img)):
        blocks, bins = model.detect(img[e])
        b = bins == lab[e, len(BLOCKS):].tolist()
        a = b and blocks == lab[e, :len(BLOCKS)].tolist()
        ok_bins += b
        ok_all += a
        if not a:
            wrong.append(e)
    return ok_all, ok_bins, len(img), wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--fit", default="sorting_v1")
    ap.add_argument("--test", nargs="*", default=["sorting_val", "sorting_paired_v1"])
    ap.add_argument("--out", default="scripts/advanced/visual_sorting_target_model.npz")
    args = ap.parse_args()
    if args.cmd == "fit":
        img, lab = load_frames(args.fit)
        fit(img, lab, args.out)
        sets = [args.fit] + args.test
    else:
        sets = args.test
    model = VisualSortingModel(args.out)
    for name in sets:
        img, lab = load_frames(name)
        ok_all, ok_bins, n, wrong = evaluate(model, img, lab)
        tag = " (fit set)" if args.cmd == "fit" and name == args.fit else ""
        print(f"{name}{tag}: all six colors right {ok_all}/{n}, bins right {ok_bins}/{n}, wrong episodes {wrong[:20]}")


if __name__ == "__main__":
    main()
