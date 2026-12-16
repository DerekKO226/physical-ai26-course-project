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



# Evaluation variants: two blocks of one color, and colors outside the demonstrations.


def _variant_term(sorting, seed=7, **params):
    env = SimpleNamespace(num_envs=1, device="cpu", cfg=SimpleNamespace(seed=seed))
    return sorting.assign_sorting_colors(SimpleNamespace(params=params), env)


def test_same_color_pair_shares_a_bin_and_leaves_a_distractor(sorting):
    sets = list(sorting.TRAIN_COLOR_SETS)
    term = _variant_term(sorting, color_sets=sets, same_color_blocks=2)
    odd, targets = set(), set()
    for _ in range(300):
        blocks, bins = term.draw(0)
        assert len(set(blocks.values())) == 2 and len(set(bins.values())) == 3
        assert set(blocks.values()) < set(bins.values())
        assert frozenset(bins.values()) in {frozenset(s) for s in sets}
        values = list(blocks.values())
        odd.add(next(k for k, c in enumerate(values) if values.count(c) == 1))
        targets.add(_targets(sorting, blocks, bins))
    assert odd == {0, 1, 2}
    assert len(targets) == 18  # 3 odd blocks x 3 bins of the pair x 2 bins of the odd block


def test_same_color_rejects_paired_layouts_and_other_counts(sorting):
    with pytest.raises(ValueError):
        _variant_term(sorting, same_color_blocks=2, layout_repeats=3)
    with pytest.raises(ValueError):
        _variant_term(sorting, same_color_blocks=3)


def test_novel_colors_are_new_and_leave_the_training_sets_alone(sorting):
    assert not set(sorting.NOVEL_PALETTE) & set(sorting.PALETTE)
    assert len(sorting.ALL_COLOR_SETS) == 20 and len(sorting.TRAIN_COLOR_SETS) == 16
    term = _variant_term(sorting, color_sets=list(sorting.NOVEL_COLOR_SETS))
    seen = {frozenset(term.draw(0)[0].values()) for _ in range(100)}
    assert seen == {frozenset(s) for s in sorting.NOVEL_COLOR_SETS} and len(seen) == 4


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


# Rollout seeding (course fix 46249f8, merged 12-14): with counted episode ids from scripts/rollout.py, each episode's
# light, object offsets and colors depend only on the seed and the episode id, and an auto-reset restores them.


def _rollout_ids(env, ids, explicit=True):
    env._rollout_episode_ids = list(ids)
    env._rollout_explicit_reset = explicit


def test_rollout_light_keyed_by_episode(domain):
    kw = dict(intensity_range=(2500.0, 8000.0), color_variation=0.2, textures=[], color_temperature_range=(3000.0, 6500.0))
    cfg = SimpleNamespace(params={"asset_cfg": SimpleNamespace(name="rect_light")})
    asset = SimpleNamespace(name="rect_light")

    def lights(env):
        return [(p.attrs["inputs:intensity"].value, p.attrs["inputs:colorTemperature"].value) for p in env.scene.prims]

    env4 = _light_env(4)
    term4 = domain.randomize_light(cfg, env4)
    _rollout_ids(env4, [8, 9, 10, 11])
    term4(env4, None, asset_cfg=asset, **kw)
    first = lights(env4)
    env2 = _light_env(2)
    term2 = domain.randomize_light(cfg, env2)
    term2(env2, None, asset_cfg=asset, **kw)  # a draw outside rollout must not shift the episodes
    _rollout_ids(env2, [10, 11])
    term2(env2, None, asset_cfg=asset, **kw)
    assert lights(env2) == first[2:]
    assert len(set(first)) == 4
    env4.scene.prims[1].attrs["inputs:intensity"].Set(0.0)
    _rollout_ids(env4, [8, 9, 10, 11], explicit=False)  # auto-reset of env 1
    term4(env4, torch.tensor([1]), asset_cfg=asset, **kw)
    assert lights(env4) == first


def test_rollout_objects_keyed_by_episode(domain):
    names = {"bridge": (3.45, 0.82), "cylinder": (3.33, 0.82), "triangle": (3.39, 0.72)}
    ranges = {name: {"x": (-0.05, 0.05), "y": (-0.05, 0.05)} for name in names}

    def make(n):
        scene = {name: _Asset(n, xy) for name, xy in names.items()}
        return SimpleNamespace(num_envs=n, device="cpu", cfg=SimpleNamespace(seed=42), scene=_Scene(scene, torch.zeros(n, 3)))

    def poses(env, e):
        return torch.cat([env.scene[name].written[e] for name in names])

    env4, env2 = make(4), make(2)
    _rollout_ids(env4, [20, 21, 22, 23])
    domain.reset_objects_apart(env4, torch.arange(4), ranges, 0.08, 5)
    torch.manual_seed(123)
    _rollout_ids(env2, [22, 23])
    domain.reset_objects_apart(env2, torch.arange(2), ranges, 0.08, 5)
    assert torch.equal(poses(env2, 0), poses(env4, 2)) and torch.equal(poses(env2, 1), poses(env4, 3))
    assert not torch.equal(poses(env4, 0), poses(env4, 1))
    before = poses(env4, 1).clone()
    _rollout_ids(env4, [20, 21, 22, 23], explicit=False)
    domain.reset_objects_apart(env4, torch.tensor([1]), ranges, 0.08, 5)
    assert torch.equal(poses(env4, 1), before)


def test_rollout_colors_keyed_by_episode(sorting, domain, monkeypatch):
    omni = types.ModuleType("omni")
    usd = types.ModuleType("omni.usd")
    usd.get_context = lambda: SimpleNamespace(get_stage=lambda: None)
    omni.usd = usd
    sim_pkg = types.ModuleType("simulator")
    sim_pkg.__path__ = []
    utils_pkg = types.ModuleType("simulator.utils")
    utils_pkg.__path__ = []
    factors = types.ModuleType("simulator.utils.scene_factors")
    factors.object_prim_path = lambda scene, name, env_id: f"{env_id}/{name}"
    for name, mod in {"omni": omni, "omni.usd": usd, "simulator": sim_pkg, "simulator.utils": utils_pkg,
                      "simulator.utils.scene_factors": factors, "simulator.utils.domain_randomization": domain}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sorting, "_set_diffuse", lambda stage, path, rgb: None)

    def colors(env):
        return [(env.sorting_block_colors[e], env.sorting_bin_colors[e]) for e in range(env.num_envs)]

    term4, env4 = _colors_term(sorting, 4, 1)
    term2, env2 = _colors_term(sorting, 2, 1)
    env4.scene = env2.scene = None
    _rollout_ids(env4, [4, 5, 6, 7])
    term4(env4, None)
    first = colors(env4)
    term2(env2, None)  # a draw outside rollout must not shift the episodes
    _rollout_ids(env2, [6, 7])
    term2(env2, None)
    assert colors(env2) == first[2:]
    _rollout_ids(env4, [4, 5, 6, 7], explicit=False)
    term4(env4, torch.tensor([0]))
    assert colors(env4) == first
    for e, (blocks, bins) in enumerate(first):
        target = _targets(sorting, blocks, bins)
        assert env4.sorting_target_bin[e].tolist() == list(target)


# Counterfactual evaluation (rollout_scene_repeats = 3): three consecutive counted episodes share the scene and
# differ only in the bin colors, rotated so that every block's answer is each bin once.


def test_rotate_bins_moves_every_answer_one_bin(sorting):
    bins = dict(zip(sorting.BIN_NAMES, ("red", "blue", "green")))
    blocks = dict(zip(sorting.BLOCK_NAMES, ("blue", "green", "red")))
    assert sorting.rotate_bins(bins, 0) == bins
    targets = [_targets(sorting, blocks, sorting.rotate_bins(bins, s)) for s in range(3)]
    for b in range(3):
        assert [t[b] for t in targets] == [(targets[0][b] + s) % 3 for s in range(3)]


def test_counterfactual_scene_shared_and_bins_rotated(sorting, domain, monkeypatch):
    omni = types.ModuleType("omni")
    usd = types.ModuleType("omni.usd")
    usd.get_context = lambda: SimpleNamespace(get_stage=lambda: None)
    omni.usd = usd
    sim_pkg = types.ModuleType("simulator")
    sim_pkg.__path__ = []
    utils_pkg = types.ModuleType("simulator.utils")
    utils_pkg.__path__ = []
    factors = types.ModuleType("simulator.utils.scene_factors")
    factors.object_prim_path = lambda scene, name, env_id: f"{env_id}/{name}"
    for name, mod in {"omni": omni, "omni.usd": usd, "simulator": sim_pkg, "simulator.utils": utils_pkg,
                      "simulator.utils.scene_factors": factors, "simulator.utils.domain_randomization": domain}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sorting, "_set_diffuse", lambda stage, path, rgb: None)

    term, env = _colors_term(sorting, 4, 1)
    env.scene = None
    env.cfg.rollout_scene_repeats = 3
    draws = []
    for start in (0, 4):
        _rollout_ids(env, range(start, start + 4))
        term(env, None)
        draws += [(env.sorting_block_colors[e], env.sorting_bin_colors[e], env.sorting_target_bin[e].tolist()) for e in range(4)]
    for scene in range(2):
        group = draws[3 * scene: 3 * scene + 3]
        assert all(g[0] == group[0][0] for g in group)  # same block colors
        assert all(set(g[1].values()) == set(group[0][1].values()) for g in group)
        for b in range(3):
            assert sorted(g[2][b] for g in group) == [0, 1, 2]  # every answer once
    assert draws[0][0] != draws[3][0] or draws[0][1] != draws[3][1]  # a new scene

    # light and object offsets: same key within a scene, a new one for the next
    assert [domain._rollout_episode_id(env, e) for e in range(4)] == [1, 1, 2, 2]
    assert [domain._rollout_scene_variant(env, e) for e in range(4)] == [1, 2, 0, 1]
    env.cfg.rollout_scene_repeats = 1
    assert [domain._rollout_episode_id(env, e) for e in range(4)] == [4, 5, 6, 7]
