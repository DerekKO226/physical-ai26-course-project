"""Paired demonstrations of Toy Blocks Color Sorting (layout_repeats): Latin-square bins, repeated layouts.

IsaacLab is not available here: sorting.py and domain_randomization.py are loaded with minimal stand-ins for the
IsaacLab names they import (as in test_color_sorting_progress.py). The env and the USD prims are fakes.
"""

from __future__ import annotations

import importlib.util
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SORTING = ROOT / "packages/simulator/src/simulator/tasks/toy_blocks_color_sorting/sorting.py"
DOMAIN = ROOT / "packages/simulator/src/simulator/utils/domain_randomization.py"


def _stub_isaaclab(monkeypatch):
    isaaclab = types.ModuleType("isaaclab")
    managers = types.ModuleType("isaaclab.managers")
    managers.EventTermCfg = SimpleNamespace
    managers.ManagerTermBase = type("ManagerTermBase", (), {"__init__": lambda self, cfg, env: None})
    managers.SceneEntityCfg = lambda name: SimpleNamespace(name=name)
    utils = types.ModuleType("isaaclab.utils")
    math_mod = types.ModuleType("isaaclab.utils.math")
    math_mod.quat_apply_inverse = lambda q, v: v
    math_mod.sample_uniform = lambda low, high, size, device: low + (high - low) * torch.rand(size)
    math_mod.quat_from_euler_xyz = lambda r, p, y: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(len(r), 1)
    math_mod.quat_mul = lambda a, b: a
    assets = types.ModuleType("isaaclab.utils.assets")
    assets.NVIDIA_NUCLEUS_DIR = "nucleus"
    for name, mod in {"isaaclab": isaaclab, "isaaclab.managers": managers, "isaaclab.utils": utils,
                      "isaaclab.utils.math": math_mod, "isaaclab.utils.assets": assets}.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sorting(monkeypatch):
    _stub_isaaclab(monkeypatch)
    return _load("sorting_paired_under_test", SORTING)


@pytest.fixture
def domain(monkeypatch):
    _stub_isaaclab(monkeypatch)
    pkg = types.ModuleType("fakepkg")
    pkg.__path__ = []
    factors = types.ModuleType("fakepkg.scene_factors")
    factors.is_env_scoped = lambda scene, name: True
    factors.env_prims = lambda scene, name, ids: [scene.prims[i] for i in ids]
    monkeypatch.setitem(sys.modules, "fakepkg", pkg)
    monkeypatch.setitem(sys.modules, "fakepkg.scene_factors", factors)
    module = _load("fakepkg.domain_randomization", DOMAIN)
    yield module
    sys.modules.pop("fakepkg.domain_randomization", None)


def _colors_term(sorting, num_envs, repeats, seed=7):
    env = SimpleNamespace(num_envs=num_envs, device="cpu", cfg=SimpleNamespace(seed=seed))
    cfg = SimpleNamespace(params={"color_sets": list(sorting.TRAIN_COLOR_SETS), "layout_repeats": repeats})
    return sorting.assign_sorting_colors(cfg, env), env


def _targets(sorting, block_colors, bin_colors):
    inverse = {c: sorting.BIN_NAMES.index(b) for b, c in bin_colors.items()}
    return tuple(inverse[block_colors[b]] for b in sorting.BLOCK_NAMES)


def test_single_layout_keeps_the_original_draws(sorting):
    term, _ = _colors_term(sorting, 1, 1)
    rng = random.Random("7:sorting_colors")
    sets = list(sorting.TRAIN_COLOR_SETS)
    for _ in range(50):
        colors = list(rng.choice(sets)); rng.shuffle(colors)
        bins = list(colors); rng.shuffle(bins)
        assert term.draw(0) == (dict(zip(sorting.BLOCK_NAMES, colors)), dict(zip(sorting.BIN_NAMES, bins)))


def test_paired_groups_are_latin_squares(sorting):
    term, _ = _colors_term(sorting, 2, 3)
    held = {frozenset(s) for s in sorting.HELDOUT_COLOR_SETS}
    groups = {0: [], 1: []}
    for step in range(60):  # interleaved resets of two envs, unequal rates
        env_id = 0 if step % 3 else 1
        blocks, bins = term.draw(env_id)
        assert len(set(blocks.values())) == 3 and set(bins.values()) == set(blocks.values())
        assert frozenset(blocks.values()) not in held
        groups[env_id].append(_targets(sorting, blocks, bins))
    for seq in groups.values():
        for g in range(0, len(seq) - len(seq) % 3, 3):
            group = seq[g : g + 3]
            for b in range(3):
                assert sorted(t[b] for t in group) == [0, 1, 2]  # every block to every bin once
    firsts = {seq[g] for seq in groups.values() for g in range(0, len(seq) - 2, 3)}
    assert len(firsts) > 1  # the base order is drawn, not fixed


def test_paired_bins_independent_of_layout_over_dataset(sorting):
    term, _ = _colors_term(sorting, 4, 3)
    counts = torch.zeros(3, 3)
    for k in range(300):
        blocks, bins = term.draw(k % 4)
        for b, t in enumerate(_targets(sorting, blocks, bins)):
            counts[b, t] += 1
    assert torch.all(counts == 100)  # 25 groups per env x 4 envs, each block once per bin per group


def test_repeats_out_of_range(sorting):
    with pytest.raises(ValueError):
        _colors_term(sorting, 1, 4)


class _Attr:
    def __init__(self):
        self.value = None

    def Set(self, v):
        self.value = v


class _Prim:
    def __init__(self, path):
        self.path = path
        self.attrs = {}

    def GetAttribute(self, name):
        return self.attrs.setdefault(name, _Attr())

    def GetPath(self):
        return self.path


def _light_env(num_envs):
    scene = SimpleNamespace(prims=[_Prim(f"/World/envs/env_{i}/light") for i in range(num_envs)])
    return SimpleNamespace(num_envs=num_envs, device="cpu", cfg=SimpleNamespace(seed=3), scene=scene)


def test_light_layouts_repeat_and_single_matches_original(domain):
    kw = dict(intensity_range=(2500.0, 8000.0), color_variation=0.0, textures=[], color_temperature_range=(3000.0, 6500.0))
    env = _light_env(2)
    cfg = SimpleNamespace(params={"asset_cfg": SimpleNamespace(name="rect_light")})
    term = domain.randomize_light_layouts(cfg, env)
    seen = {0: [], 1: []}
    for env_id in [0, 1, 0, 0, 1, 0, 1, 1, 0, 1]:
        term(env, torch.tensor([env_id]), asset_cfg=SimpleNamespace(name="rect_light"), repeats=3, **kw)
        a = env.scene.prims[env_id].attrs
        seen[env_id].append((a["inputs:intensity"].value, a["inputs:colorTemperature"].value))
    for seq in seen.values():
        assert seq[0] == seq[1] == seq[2] and seq[3] != seq[2]
    assert seen[0][0] != seen[1][0]

    env1 = _light_env(1)
    single = domain.randomize_light(cfg, env1)
    rng = random.Random("3:rect_light")
    for _ in range(5):
        single(env1, torch.tensor([0]), asset_cfg=SimpleNamespace(name="rect_light"), **kw)
        intensity = rng.uniform(2500.0, 8000.0)
        [rng.uniform(0.0, 0.0) for _ in range(3)]
        temp = rng.uniform(3000.0, 6500.0)
        assert env1.scene.prims[0].attrs["inputs:intensity"].value == intensity
        assert env1.scene.prims[0].attrs["inputs:colorTemperature"].value == temp


class _Asset:
    def __init__(self, num_envs, xy):
        self.data = SimpleNamespace(default_root_state=torch.tensor([[*xy, 0.4, 1.0, 0, 0, 0] + [0.0] * 6] * num_envs))
        self.written = {}

    def write_root_pose_to_sim(self, pose, env_ids):
        for i, e in enumerate(env_ids.tolist()):
            self.written[e] = pose[i, :2].clone()

    def write_root_velocity_to_sim(self, vel, env_ids):
        pass


def test_object_layouts_repeat_per_env(domain):
    n = 2
    names = {"bridge": (3.45, 0.82), "cylinder": (3.33, 0.82), "triangle": (3.39, 0.72)}
    scene = {name: _Asset(n, xy) for name, xy in names.items()}
    env = SimpleNamespace(num_envs=n, device="cpu", scene=_Scene(scene, torch.zeros(n, 3)))
    ranges = {name: {"x": (-0.05, 0.05), "y": (-0.05, 0.05)} for name in names}
    cfg = SimpleNamespace(params={"pose_ranges": ranges})
    term = domain.reset_objects_apart_layouts(cfg, env)
    seen = {0: [], 1: []}
    torch.manual_seed(0)
    for env_id in [0, 1, 0, 1, 0, 0, 1, 1]:
        term(env, torch.tensor([env_id]), pose_ranges=ranges, min_distance=0.08, max_retries=5, repeats=3)
        seen[env_id].append(torch.cat([scene[name].written[env_id] for name in names]))
    for seq in seen.values():
        assert torch.equal(seq[0], seq[1]) and torch.equal(seq[1], seq[2]) and not torch.equal(seq[2], seq[3])
    assert not torch.equal(seen[0][0], seen[1][0])
    for seq in seen.values():  # inside the range
        xy = seq[0].view(3, 2)
        for k, (x, y) in enumerate(names.values()):
            assert abs(xy[k, 0] - x) <= 0.05 + 1e-6 and abs(xy[k, 1] - y) <= 0.05 + 1e-6


class _Scene(dict):
    def __init__(self, assets, origins):
        super().__init__(assets)
        self.env_origins = origins


def test_repeats_one_uses_the_original_terms(domain):
    assert domain.randomize_objects_apart({"a": {}}, 0.08).func is domain.reset_objects_apart
    assert domain.randomize_light_conditions("l", textures=[]).func is domain.randomize_light
    assert domain.randomize_objects_apart({"a": {}}, 0.08, repeats=3).func is domain.reset_objects_apart_layouts
    assert domain.randomize_light_conditions("l", textures=[], repeats=3).func is domain.randomize_light_layouts
