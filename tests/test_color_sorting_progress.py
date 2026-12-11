"""Color Sorting bin checks (sorting.py) and the rollout's per-episode progress record (EpisodeProgress).

Neither IsaacLab nor Isaac Sim is available here: sorting.py is loaded with minimal stand-ins for the three IsaacLab
names it imports, and EpisodeProgress is taken out of scripts/rollout.py with ast (importing rollout.py starts the
app). The scene is a fake with the attributes the code reads: ``env.scene[name].data.root_pos_w / root_quat_w``.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SORTING = ROOT / "packages/simulator/src/simulator/tasks/toy_blocks_color_sorting/sorting.py"
ROLLOUT = ROOT / "scripts/rollout.py"
RANGES = {"x_range": (-0.054, 0.054), "y_range": (-0.054, 0.054), "z_range": (0.0, 0.06)}
BIN_XY = {"bin_1": (3.02, 0.67), "bin_2": (3.02, 0.83), "bin_3": (3.02, 0.99)}
ARM = [f"panda_joint{i}" for i in range(1, 8)]


def _quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    w, xyz = quat[..., :1], quat[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec - w * t + torch.cross(xyz, t, dim=-1)


@pytest.fixture
def sorting(monkeypatch):
    isaaclab = types.ModuleType("isaaclab")
    managers = types.ModuleType("isaaclab.managers")
    managers.EventTermCfg = SimpleNamespace
    managers.ManagerTermBase = object
    utils = types.ModuleType("isaaclab.utils")
    math_mod = types.ModuleType("isaaclab.utils.math")
    math_mod.quat_apply_inverse = _quat_apply_inverse
    for name, mod in {"isaaclab": isaaclab, "isaaclab.managers": managers, "isaaclab.utils": utils,
                      "isaaclab.utils.math": math_mod}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("sorting_under_test", SORTING)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeEnv:
    """num_envs envs; blocks at given (x, y, z), bins on the table at BIN_XY, identity rotations."""

    def __init__(self, sorting, block_pos: dict[str, list[tuple[float, float, float]]], target: list[list[int]]):
        self.num_envs = len(target)
        self.device = "cpu"
        self.step_dt = 1 / 60
        self.scene = {}
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * self.num_envs)
        for name, (x, y) in BIN_XY.items():
            pos = torch.tensor([[x, y, 0.38]] * self.num_envs)
            self.scene[name] = SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_quat_w=identity))
        for name, positions in block_pos.items():
            self.scene[name] = SimpleNamespace(
                data=SimpleNamespace(root_pos_w=torch.tensor(positions), root_quat_w=identity.clone())
            )
        self.scene["robot"] = SimpleNamespace(
            data=SimpleNamespace(joint_names=ARM + ["panda_finger_joint1"], joint_vel=torch.ones(self.num_envs, 8))
        )
        self.sorting_target_bin = torch.tensor(target)
        colors = ("red", "green", "blue")
        self.sorting_block_colors = [dict(zip(sorting.BLOCK_NAMES, colors)) for _ in range(self.num_envs)]
        self.sorting_bin_colors = [
            {sorting.BIN_NAMES[k]: colors[b] for b, k in enumerate(row)} for row in target
        ]

    def move(self, block: str, env_id: int, pos: tuple[float, float, float]) -> None:
        self.scene[block].data.root_pos_w[env_id] = torch.tensor(pos)


def _in(bin_name: str, dz: float = 0.02) -> tuple[float, float, float]:
    x, y = BIN_XY[bin_name]
    return (x + 0.01, y - 0.01, 0.38 + dz)


TABLE = (3.4, 0.8, 0.384)


def test_block_bins_finds_any_bin_and_blocks_in_bins_only_the_target(sorting) -> None:
    # env 0: every block in its target bin; env 1: bridge in the wrong bin, cylinder on the table, triangle right.
    env = FakeEnv(
        sorting,
        {
            "bridge": [_in("bin_3"), _in("bin_1")],
            "cylinder": [_in("bin_1"), TABLE],
            "triangle": [_in("bin_2"), _in("bin_2")],
        },
        target=[[2, 0, 1], [2, 0, 1]],
    )
    placed = sorting.block_bins(env, **RANGES)
    assert placed.tolist() == [[2, 0, 1], [0, -1, 1]]
    assert sorting.blocks_in_bins(env, **RANGES).tolist() == [[True, True, True], [False, False, True]]
    assert sorting.all_blocks_sorted(env, **RANGES).tolist() == [True, False]


def test_block_above_the_bin_walls_is_not_inside(sorting) -> None:
    env = FakeEnv(sorting, {"bridge": [_in("bin_1", dz=0.07)], "cylinder": [TABLE], "triangle": [TABLE]},
                  target=[[0, 1, 2]])
    assert sorting.block_bins(env, **RANGES).tolist() == [[-1, -1, -1]]


def _episode_progress_class(sorting_module):
    tree = ast.parse(ROLLOUT.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EpisodeProgress")
    namespace = {"torch": torch, "FRANKA_JOINT_NAMES": ARM + ["panda_finger_joint1"], "ManagerBasedRLEnv": object}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROLLOUT), "exec"), namespace)  # noqa: S102
    return namespace["EpisodeProgress"]


@pytest.fixture
def progress_cls(sorting, monkeypatch):
    package = types.ModuleType("simulator.tasks.toy_blocks_color_sorting")
    package.sorting = sorting
    for name in ("simulator", "simulator.tasks"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "simulator.tasks.toy_blocks_color_sorting", package)
    monkeypatch.setitem(sys.modules, "simulator.tasks.toy_blocks_color_sorting.sorting", sorting)
    return _episode_progress_class(sorting)


def _cfg():
    return SimpleNamespace(terminations=SimpleNamespace(success=SimpleNamespace(params=dict(RANGES))))


def test_progress_records_wrong_bin_lift_and_keeps_the_round_colors(sorting, progress_cls) -> None:
    env = FakeEnv(sorting, {"bridge": [TABLE, TABLE], "cylinder": [TABLE, TABLE], "triangle": [TABLE, TABLE]},
                  target=[[2, 0, 1], [1, 2, 0]])
    progress = progress_cls(env, _cfg())
    assert progress.sorting is sorting and progress.object_names == list(sorting.BLOCK_NAMES)
    running = torch.tensor([True, True])

    # env 0: bridge lifted 15 cm, then put in bin_1 (target bin_3); triangle into its own bin_2.
    env.move("bridge", 0, (3.3, 0.8, 0.534))
    progress.update(running)
    env.move("bridge", 0, _in("bin_1"))
    env.move("triangle", 0, _in("bin_2"))
    progress.update(running)
    # env 1 ends (succeeded) here; the auto-reset then recolors it and moves its blocks: not tracked any more.
    env.sorting_target_bin[1] = torch.tensor([0, 1, 2])
    env.sorting_block_colors[1] = {"bridge": "cyan", "cylinder": "purple", "triangle": "yellow"}
    env.move("bridge", 1, _in("bin_1"))
    progress.update(torch.tensor([True, False]))

    failed = progress.record(0, succeeded=False)
    assert failed["placed_in"] == {"bridge": "bin_1", "cylinder": None, "triangle": "bin_2"}
    assert failed["target_bin"] == {"bridge": "bin_3", "cylinder": "bin_1", "triangle": "bin_2"}
    assert failed["objects_in_box"] == {"bridge": False, "cylinder": False, "triangle": True}
    assert failed["num_in_box"] == 1
    assert failed["lift_m"]["bridge"] == pytest.approx(0.15, abs=1e-3)
    assert failed["first_in_box_s"]["triangle"] == pytest.approx(2 / 60, abs=1e-3)
    assert failed["first_in_box_s"]["bridge"] is None
    assert failed["block_colors"] == {"bridge": "red", "cylinder": "green", "triangle": "blue"}
    assert failed["bin_colors"] == {"bin_3": "red", "bin_1": "green", "bin_2": "blue"}

    succeeded = progress.record(1, succeeded=True)
    assert succeeded["placed_in"] == {"bridge": "bin_2", "cylinder": "bin_3", "triangle": "bin_1"}
    assert succeeded["num_in_box"] == 3
    assert succeeded["block_colors"] == {"bridge": "red", "cylinder": "green", "triangle": "blue"}
    assert succeeded["lift_m"]["bridge"] == pytest.approx(0.0, abs=1e-6)  # the post-reset move is not tracked


def test_progress_without_containers_has_only_idle_fields(sorting, progress_cls) -> None:
    env = FakeEnv(sorting, {"bridge": [TABLE], "cylinder": [TABLE], "triangle": [TABLE]}, target=[[0, 1, 2]])
    del env.sorting_target_bin
    progress = progress_cls(env, _cfg())
    progress.update(torch.tensor([True]))
    assert set(progress.record(0, succeeded=False)) == {"tracked_steps", "idle_fraction", "max_idle_s"}
