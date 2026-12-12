"""P2: the target-bin state of add_sorting_target_state.py (datasets) and rollout.py (--state_sorting_target) agree.

rollout.py starts the app on import, so its two definitions are taken out with ast (as in
test_color_sorting_progress.py).
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "scripts/rollout.py"
CONVERT = ROOT / "scripts/advanced/add_sorting_target_state.py"
PALETTE = {"red": (0.75, 0.04, 0.04), "yellow": (0.85, 0.65, 0.02), "blue": (0.04, 0.12, 0.80), "green": (0.05, 0.50, 0.06)}


@pytest.fixture
def convert():
    spec = importlib.util.spec_from_file_location("add_sorting_target_state_under_test", CONVERT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rollout_defs():
    tree = ast.parse(ROLLOUT.read_text())
    nodes = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "sorting_target_state")
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SORTING_TARGET_NAMES" for t in n.targets))
    ]
    assert len(nodes) == 2
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROLLOUT), "exec"), namespace)  # noqa: S102
    return namespace


def test_names_agree(convert, rollout_defs):
    assert convert.TARGET_NAMES == rollout_defs["SORTING_TARGET_NAMES"]


@pytest.mark.parametrize("target", [(0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1)])
def test_encoding_agrees(convert, rollout_defs, target):
    block_colors = ("red", "blue", "yellow")
    bin_colors = [None] * 3
    for b, k in enumerate(target):
        bin_colors[k] = block_colors[b]
    colors = {name: np.array([PALETTE[c]] * 4, np.float32) for name, c in zip(convert.BLOCKS, block_colors)}
    colors.update({name: np.array([PALETTE[c]] * 4, np.float32) for name, c in zip(convert.BINS, bin_colors)})
    from_dataset = convert.target_onehot(colors)
    env = SimpleNamespace(sorting_target_bin=torch.tensor([target] * 4))
    from_rollout = rollout_defs["sorting_target_state"](env).numpy()
    assert from_dataset.shape == (4, 9)
    np.testing.assert_array_equal(from_dataset, from_rollout)
    for b, k in enumerate(target):  # bin k of block b is set
        assert from_dataset[0, 3 * b + k] == 1.0 and from_dataset[0].sum() == 3


def test_missing_bin_color_raises(convert):
    colors = {name: np.array([PALETTE["red"]], np.float32) for name in convert.BLOCKS}
    colors.update({name: np.array([PALETTE["green"]], np.float32) for name in convert.BINS})
    with pytest.raises(ValueError):
        convert.target_onehot(colors)
