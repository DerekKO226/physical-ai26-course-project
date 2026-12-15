"""Visual-CST color reading (scripts/advanced/visual_sorting_target.py) on synthetic front images built from the
fitted model: wooden table, bins painted in their masks, blocks as small patches at the fitted block positions."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/advanced/visual_sorting_target.py"
MODEL = ROOT / "scripts/advanced/visual_sorting_target_model.npz"

spec = importlib.util.spec_from_file_location("visual_sorting_target", SCRIPT)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

RGB = {  # rendered look of each color (saturated), hue close to the fitted centers
    "red": (200, 25, 25), "yellow": (215, 175, 20), "green": (35, 160, 40),
    "cyan": (20, 150, 160), "blue": (30, 60, 210), "purple": (150, 30, 170),
}


def scene(model, blocks, bins, hidden=()):
    img = np.empty((480, 640, 3), np.float32)
    img[:] = np.array((225, 190, 145)) / 255  # wood, saturation 0.36 > table max but below 0.4
    for k, c in enumerate(bins):
        img[model.bin_masks[k]] = np.array(RGB[c]) / 255
    for i, c in enumerate(blocks):
        if i in hidden:
            continue
        y, x = model.mu[i].round().astype(int)
        img[y - 5:y + 5, x - 5:x + 5] = np.array(RGB[c]) / 255
    return img


@pytest.mark.parametrize("hidden", [(), (2,)])
def test_reads_every_assignment(hidden):
    model = V.VisualSortingModel(str(MODEL))
    for colors in [("red", "blue", "green"), ("yellow", "cyan", "purple"), ("purple", "red", "cyan")]:
        for blocks in itertools.permutations(colors):
            bins = colors
            img = scene(model, blocks, bins, hidden)
            got_blocks, got_bins = model.detect((img * 255).astype(np.uint8))
            assert [V.COLORS[c] for c in got_bins] == list(bins)
            assert [V.COLORS[c] for c in got_blocks] == list(blocks)
            assert model.target_bins(img) == [bins.index(c) for c in blocks]


def test_repeated_bin_color_abstains():
    model = V.VisualSortingModel(str(MODEL))
    img = scene(model, ("red", "blue", "green"), ("red", "red", "green"))
    blocks, bins = model.detect(img)
    assert [V.COLORS[c] for c in bins] == ["red", "red", "green"]
    assert model.assignment(img) is None
    assert model.target_bins(img) is None
    assert V.VisualSortingModel.assignment_of([0, 4, 2], [2, 0, 4]) == (1, 2, 0)
