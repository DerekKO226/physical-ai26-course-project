"""Color schedule of Toy Blocks Color Matching (matching.color_case): coverage, balance and the same-color modes.

IsaacLab is not available here: the modules are loaded with minimal stand-ins (as in test_paired_layouts.py).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

TASKS = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator/tasks"


@pytest.fixture
def matching(monkeypatch):
    stubs = {}
    for name in ("isaaclab", "isaaclab.managers", "isaaclab.utils", "isaaclab.utils.math", "simulator", "simulator.tasks",
                 "simulator.tasks.toy_blocks_color_sorting"):
        stubs[name] = types.ModuleType(name)
    stubs["isaaclab.managers"].EventTermCfg = SimpleNamespace
    stubs["isaaclab.managers"].ManagerTermBase = type("T", (), {"__init__": lambda self, cfg, env: None})
    stubs["isaaclab.utils.math"].quat_apply_inverse = lambda q, v: v
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name, path in (("simulator.tasks.toy_blocks_color_sorting.sorting", TASKS / "toy_blocks_color_sorting/sorting.py"),
                       ("matching_under_test", TASKS / "toy_blocks_color_matching/matching.py")):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


def test_palettes_are_disjoint(matching):
    assert not set(matching.TRAIN_COLORS) & set(matching.NOVEL_COLORS)
    assert len(matching.TRAIN_COLOR_SETS) == len(matching.NOVEL_COLOR_SETS) == 10


def test_180_demonstrations_cover_every_case_three_times_and_every_bin(matching):
    eps = [matching.color_case("distinct", matching.TRAIN_COLOR_SETS, 11, i) for i in range(180)]
    for start in range(0, 180, 60):
        assert len({tuple(b.values()) for b, _ in eps[start:start + 60]}) == 60
    bins = {}
    for blocks, b in eps:
        assert set(blocks.values()) == set(b.values()) and len(set(b.values())) == 3
        order = list(b.values())
        for block, color in blocks.items():
            bins.setdefault((tuple(blocks.values()), block), []).append(order.index(color))
    assert all(sorted(v) == [0, 1, 2] for v in bins.values())


@pytest.mark.parametrize("sets", ["TRAIN_COLOR_SETS", "NOVEL_COLOR_SETS"])
def test_50_distinct_episodes_have_each_color_set_five_times(matching, sets):
    eps = [matching.color_case("distinct", getattr(matching, sets), 42, i) for i in range(50)]
    assert set(Counter(frozenset(b.values()) for b, _ in eps).values()) == {5}


def test_same_color_modes(matching):
    two = [matching.color_case("two_same", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    assert all(sorted(Counter(b.values()).values()) == [1, 2] for b, _ in two)
    one = [matching.color_case("one_same", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    assert all(len(set(b.values())) == 1 for b, _ in one)
    assert set(Counter(b["bridge"] for b, _ in one).values()) == {10}
    for blocks, bins in two + one:
        assert len(set(bins.values())) == 3 and set(blocks.values()) <= set(bins.values())
    where = Counter(list(bins.values()).index(blocks["bridge"]) for blocks, bins in one)
    assert len(where) == 3 and min(where.values()) >= 8


def test_recording_counts_episodes_over_envs_and_rollout_uses_the_episode_id(matching):
    env = SimpleNamespace(num_envs=4, device="cpu", cfg=SimpleNamespace(seed=11))
    cfg = SimpleNamespace(params={"color_sets": list(matching.TRAIN_COLOR_SETS), "mode": "distinct"})
    term = matching.assign_matching_colors(cfg, env)
    drawn = [term.draw(i % 4) for i in range(60)]
    assert drawn == [matching.color_case("distinct", matching.TRAIN_COLOR_SETS, 11, i) for i in range(60)]
    assert term.draw(2, None, 5) == drawn[5]
