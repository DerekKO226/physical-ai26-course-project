"""Color-permutation augmentation (scripts/advanced/color_permute.py, exp log 12.20) on synthetic pixels."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("color_permute", ROOT / "scripts/advanced/color_permute.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def test_draw_never_uses_heldout_sets_and_is_a_bijection():
    p = C.ColorPermuter(keep_original=0.0)
    rng = np.random.default_rng(0)
    held = [frozenset(C.COLORS.index(c) for c in h) for h in C.HELDOUT]
    for src in itertools.combinations(range(6), 3):
        for _ in range(30):
            m = p.draw(list(src), rng)
            assert sorted(m) == list(src) and len(set(m.values())) == 3
            assert frozenset(m.values()) not in held


def test_keep_original_fraction():
    p = C.ColorPermuter(keep_original=0.2)
    rng = np.random.default_rng(1)
    kept = sum(p.draw([0, 2, 4], rng) is None for _ in range(2000))
    assert 300 < kept < 500


def test_recolors_reference_pixels_and_keeps_table_and_gray():
    p = C.ColorPermuter()
    src, dst = [0, 3, 4], [1, 2, 5]  # red, cyan, blue -> yellow, green, purple
    mapping = dict(zip(src, dst))
    table = torch.tensor([0.85, 0.72, 0.52])  # wood: hue about 33 deg, saturation 0.39
    gray = torch.tensor([0.5, 0.5, 0.5])
    cols = [torch.tensor(C.REFERENCE[c], dtype=torch.float32) for c in src] + [table, gray]
    img = torch.stack(cols, 1)[:, :, None].expand(3, len(cols), 4).contiguous()
    out = p.apply(img, mapping)
    for i, c in enumerate(dst):
        assert torch.allclose(out[:, i, 0], torch.tensor(C.REFERENCE[c], dtype=torch.float32), atol=1e-4)
    assert torch.equal(out[:, 3], img[:, 3]) and torch.equal(out[:, 4], img[:, 4])


def test_shading_is_kept():
    p = C.ColorPermuter()
    dark = torch.tensor(C.REFERENCE[4] * 0.5, dtype=torch.float32)  # shaded blue
    img = dark[:, None, None].expand(3, 2, 2).contiguous()
    out = p.apply(img, {4: 0, 0: 1, 1: 4})
    assert torch.allclose(out[:, 0, 0], torch.tensor(C.REFERENCE[0] * 0.5, dtype=torch.float32), atol=1e-4)
