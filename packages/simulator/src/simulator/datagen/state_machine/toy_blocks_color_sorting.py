"""State machine for the Franka Toy Blocks Color Sorting task (advanced level).

Picks the blocks in a fixed order by shape (bridge, cylinder, triangle) and puts each into the bin of its own
color, read from ``env.sorting_target_bin`` (set by the task's color event). Only the place target depends on the
colors, so the grasp part of every demonstration is the same as in a single-bin task.

The motion follows the Toy Blocks Collection state machine with the settings of its demonstration dataset v6:
for every block, hover above it, approach to a pre-grasp point above it (shifted by a random xy perturbation that
the align phase removes again), align, descend slowly, close, lift, move above the bin, lower, open and retreat.
Constants can be overridden from the command line (``--sm_const NAME=VALUE``).
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_apply, quat_from_euler_xyz, quat_inv, quat_mul

from leisaac.datagen.state_machine.base import StateMachineBase

from simulator.tasks.toy_blocks_color_sorting.sorting import BIN_NAMES, BLOCK_NAMES, blocks_in_bins
from simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg import (
    BIN_INSIDE_X,
    BIN_INSIDE_Y,
    BIN_INSIDE_Z,
)

from .toy_blocks_collection import _clamp_delta, _find_body_index, _shortest_quat, _yaw_from_quat_wxyz

# ---------------------------------------------------------------------------
# Module-level constants (overridable with --sm_const)
# ---------------------------------------------------------------------------
_OBJECT_NAMES = BLOCK_NAMES  # pick order
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

# Heights of the hand (panda_hand) target above the block center or the bin floor (m).
_HOVER_Z_OFFSET = 0.3
_GRASP_Z_OFFSET = 0.02
_LIFT_Z_OFFSET = 0.4
_RELEASE_Z_OFFSET = 0.15
_PREGRASP_Z_OFFSET = 0.17
_PREGRASP_DESCENT_SPEED = 0.001  # m per step

_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Gripper yaw on top of the block's world yaw. The fingers close along the hand's local y axis; with offset 0 they
# close along the block's local y axis, which is the narrow side of all three blocks (bridge depth 3.0 cm, cylinder
# diameter 3.6 cm, triangle thickness 3.5 cm).
_GRASP_YAW_OFFSET_PER_OBJECT: dict[str, float] = {"bridge": 0.0, "cylinder": 0.0, "triangle": 0.0}
# World-frame xy nudge of the grasp point (m). The blocks' origins are their bounding-box centers.
_GRASP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "bridge": (0.0, 0.0),
    "cylinder": (0.0, 0.0),
    "triangle": (0.0, 0.0),
}
# z of the hand target while the fingers close, relative to the block center.
_GRASP_Z_AT_CLOSE_PER_OBJECT: dict[str, float] = {"bridge": 0.0, "cylinder": 0.0, "triangle": 0.0}
# World-frame xy shift of the approach / align / descend target (the hand lags behind its target while it moves).
_PREGRASP_XY_SHIFT_PER_OBJECT: dict[str, tuple[float, float]] = {
    "bridge": (0.0, 0.0),
    "cylinder": (0.0, 0.0),
    "triangle": (0.0, 0.0),
}
# Release point offset from the bin center (m).
_DROP_XY_OFFSET: tuple[float, float] = (0.0, 0.0)

# Steps per phase: hover, approach, grasp, lift, move_above_bin, lower, release (v6: hover 190, move 200). lower is
# 100 steps (v6: 50): with 50 the hand was still 16-29 cm above the bin floor and up to 10 cm off its center when the
# gripper opened, and blocks landed on the walls of the 13 cm bins (diagnose seed 2, runs cs2 / cs3).
_PHASE_DURATIONS_PER_OBJECT = (190, 60, 30, 100, 200, 100, 30)
# Steps over which the lower phase brings its target from the transport height down to the release height.
_LOWER_DESCENT_STEPS = 70
_PHASE_NAMES = ("hover", "approach", "grasp", "lift", "move_above_bin", "lower", "release")
_PREGRASP_ALIGN_STEPS = 30
_PREGRASP_DESCENT_STEPS = 70
# DART-style approach perturbation (v3b-v6): the approach target is shifted by a random xy offset (uniform direction,
# length uniform in [0, max]); the align phase moves it back linearly over its first _PREGRASP_PERTURB_RECOVER_STEPS.
_PREGRASP_PERTURB_MAX_M = 0.03
_PREGRASP_PERTURB_RECOVER_STEPS = 30
_PREGRASP_PERTURB_SEED_SALT = 1_000_003

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}


def _phase_plan(durations: tuple[int, ...]) -> list[tuple[str, int]]:
    """(name, steps) of each phase for one block, from the module constants at call time."""
    plan = list(zip(_PHASE_NAMES, durations, strict=True))
    at = _PHASE_NAMES.index("grasp")
    plan[at:at] = [("align", _PREGRASP_ALIGN_STEPS), ("descend", _PREGRASP_DESCENT_STEPS)]
    return [(name, steps) for name, steps in plan if steps > 0]


def _gripper(num_envs: int, device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


class ToyBlocksColorSortingStateMachine(StateMachineBase):
    """Scripted Franka policy that sorts the bridge, the cylinder and the triangle into the bins of their colors.

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = len(_OBJECT_NAMES) * (sum(_PHASE_DURATIONS_PER_OBJECT) + 100) + 100

    def __init__(self) -> None:
        plan = _phase_plan(self.phase_durations())
        self._phase_names: list[str] = [name for name, _ in plan]
        self._events_dt: list[int] = [steps for _, steps in plan] * len(_OBJECT_NAMES)
        self._perturb_max_m: float = _PREGRASP_PERTURB_MAX_M
        self._perturb_recover_steps: int = max(int(_PREGRASP_PERTURB_RECOVER_STEPS), 1)
        self._perturb_gen: torch.Generator | None = None
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self.reset()

    # ------------------------------------------------------------------
    # Task geometry, overridden by toy_blocks_color_matching
    # ------------------------------------------------------------------

    BIN_INSIDE = (BIN_INSIDE_X, BIN_INSIDE_Y, BIN_INSIDE_Z)

    def phase_durations(self) -> tuple[int, ...]:
        return _PHASE_DURATIONS_PER_OBJECT

    def grasp_yaw_offset(self, name: str) -> float:
        return _GRASP_YAW_OFFSET_PER_OBJECT.get(name, 0.0)

    def drop_xy_offset(self, name: str) -> tuple[float, float]:
        return _DROP_XY_OFFSET

    def release_z_offset(self) -> float:
        return _RELEASE_Z_OFFSET

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        rest = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                rest[:, idx] = _FRANKA_REST_JOINT_POS[name]
        robot.write_joint_state_to_sim(position=rest, velocity=torch.zeros_like(rest))
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    def placed_mask(self, env) -> torch.Tensor:
        """(num_envs, num_blocks) bool: each block lies inside the bin of its color."""
        return blocks_in_bins(env, *self.BIN_INSIDE)

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        return self.placed_mask(env).all(dim=1)

    def check_success(self, env) -> bool:
        return bool(self.success_mask(env).all().item())

    def check_early_failure(self, env) -> bool:
        """True if a block the arm has already finished is not in its bin (in every env)."""
        n_placed = self._current_object_idx
        if n_placed == 0:
            return False
        placed = self.placed_mask(env)[:, :n_placed]
        return not bool(placed.all().item())

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        device, num_envs = env.device, env.num_envs

        block_idx = self._current_object_idx
        name = _OBJECT_NAMES[block_idx]
        obj_pos_w = env.scene[name].data.root_pos_w.clone()
        obj_quat_w = env.scene[name].data.root_quat_w.clone()
        bin_pos_w = self.target_bin_pos_w(env, block_idx)

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase = self.phase_name
        target_quat_w = self._gripper_down_quat_w(obj_quat_w, self.grasp_yaw_offset(name))

        grasp_anchor_w = obj_pos_w.clone()
        gdx, gdy = _GRASP_XY_OFFSET_PER_OBJECT.get(name, (0.0, 0.0))
        grasp_anchor_w[:, 0] += gdx
        grasp_anchor_w[:, 1] += gdy
        pregrasp_anchor_w = grasp_anchor_w.clone()
        sdx, sdy = _PREGRASP_XY_SHIFT_PER_OBJECT.get(name, (0.0, 0.0))
        pregrasp_anchor_w[:, 0] += sdx
        pregrasp_anchor_w[:, 1] += sdy
        if self._perturb_max_m > 0.0 and phase in ("approach", "align"):
            weight = 1.0 if phase == "approach" else max(1.0 - (self._step_count + 1) / self._perturb_recover_steps, 0.0)
            pregrasp_anchor_w[:, :2] += weight * self._pregrasp_perturb(num_envs, device, obj_pos_w.dtype)

        drop_pos_w = bin_pos_w.clone()
        ddx, ddy = self.drop_xy_offset(name)
        drop_pos_w[:, 0] += ddx
        drop_pos_w[:, 1] += ddy

        target = None
        if phase == "hover":
            target = obj_pos_w.clone()
            target[:, 2] += _HOVER_Z_OFFSET
            if self._initial_ee_pos_w is not None:  # first block only, as in the Toy Blocks state machine
                alpha = min(self._step_count / max(self._events_dt[self._event] - 1, 1), 1.0)
                target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
            gripper = _GRIPPER_OPEN
        elif phase == "approach":
            target = pregrasp_anchor_w.clone()
            target[:, 2] += _PREGRASP_Z_OFFSET
            gripper = _GRIPPER_OPEN
        elif phase in ("align", "descend"):
            drop = _PREGRASP_DESCENT_SPEED * (self._step_count + 1) if phase == "descend" else 0.0
            target = pregrasp_anchor_w.clone()
            target[:, 2] += max(_PREGRASP_Z_OFFSET - drop, _GRASP_Z_OFFSET)
            gripper = _GRIPPER_OPEN
        elif phase == "grasp":
            target = grasp_anchor_w.clone()
            target[:, 2] += _GRASP_Z_AT_CLOSE_PER_OBJECT.get(name, 0.0)
            gripper = _GRIPPER_CLOSE
        elif phase == "lift":
            target = obj_pos_w.clone()
            target[:, 2] += _LIFT_Z_OFFSET
            gripper = _GRIPPER_CLOSE
        elif phase == "move_above_bin":
            target = drop_pos_w.clone()
            target[:, 2] += _LIFT_Z_OFFSET
            gripper = _GRIPPER_CLOSE
        elif phase == "lower":
            # Descend linearly from the transport height so that most of the per-step motion budget
            # (_MAX_CARTESIAN_DELTA, shared by xy and z) stays available to center the hand over the bin first; a
            # target straight at the release height lets the block come down on a bin wall.
            frac = min((self._step_count + 1) / max(_LOWER_DESCENT_STEPS, 1), 1.0)
            target = drop_pos_w.clone()
            target[:, 2] += _LIFT_Z_OFFSET - frac * (_LIFT_Z_OFFSET - self.release_z_offset())
            gripper = _GRIPPER_CLOSE
        else:  # release: open and move back up
            target = drop_pos_w.clone()
            target[:, 2] += _LIFT_Z_OFFSET
            gripper = _GRIPPER_OPEN

        return self._joint_position_action(env, target, target_quat_w, _gripper(num_envs, device, gripper))

    def target_bin_pos_w(self, env, block_idx: int) -> torch.Tensor:
        """(num_envs, 3) world position of the bin the block ``block_idx`` (of BLOCK_NAMES) belongs in."""
        bins = torch.stack([env.scene[n].data.root_pos_w for n in BIN_NAMES], dim=1)
        rows = torch.arange(env.num_envs, device=env.device)
        return bins[rows, env.sorting_target_bin[:, BLOCK_NAMES.index(_OBJECT_NAMES[block_idx])]].clone()

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return
        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return
        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True
            return
        new_obj_idx = self._event // len(self._phase_names)
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None
            self._pregrasp_perturb_xy_w = None

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._pregrasp_perturb_xy_w: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _pregrasp_perturb(self, num_envs: int, device, dtype) -> torch.Tensor:
        """The current block's approach xy offset (num_envs, 2), drawn on first use from a dedicated generator."""
        if self._pregrasp_perturb_xy_w is None or self._pregrasp_perturb_xy_w.shape[0] != num_envs:
            if self._perturb_gen is None:
                self._perturb_gen = torch.Generator(device="cpu")
                self._perturb_gen.manual_seed(torch.initial_seed() + _PREGRASP_PERTURB_SEED_SALT)
            angle = torch.rand(num_envs, generator=self._perturb_gen, dtype=torch.float64) * (2.0 * math.pi)
            length = torch.rand(num_envs, generator=self._perturb_gen, dtype=torch.float64) * self._perturb_max_m
            xy = torch.stack([length * torch.cos(angle), length * torch.sin(angle)], dim=-1)
            self._pregrasp_perturb_xy_w = xy.to(device=device, dtype=dtype)
        return self._pregrasp_perturb_xy_w

    def _gripper_down_quat_w(self, obj_quat_w: torch.Tensor, yaw_offset: float) -> torch.Tensor:
        num_envs, device, dtype = obj_quat_w.shape[0], obj_quat_w.device, obj_quat_w.dtype
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                *_GRIPPER_DOWN_YAW_OFFSET_RANGE
            )
            self._gripper_down_yaw_w = (base_yaw + yaw_offset + self._gripper_down_yaw_offset_w).clone()
        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, self._gripper_down_yaw_w)

    def _ee_pos_w(self, robot) -> torch.Tensor:
        return robot.data.body_pos_w[:, self._ee_body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        return robot.data.body_quat_w[:, self._ee_body_idx, :]

    def _joint_position_action(self, env, target_pos_w, target_quat_w, gripper_cmd) -> torch.Tensor:
        """One damped-least-squares IK step toward the target pose, as absolute joint targets plus the gripper."""
        robot = env.scene["robot"]
        root_pos_w, root_quat_inv = robot.data.root_pos_w, quat_inv(robot.data.root_quat_w)
        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root, _MAX_CARTESIAN_DELTA)
        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, axis_angle_from_quat(delta_quat_w)), _MAX_ROT_DELTA)
        pose_delta = torch.cat([delta_pos_root, delta_rot_root], dim=-1)

        jacobian = robot.root_physx_view.get_jacobians()[:, self._jacobi_body_idx, :, self._jacobi_joint_ids].clone()
        rot = matrix_from_quat(root_quat_inv)
        jacobian[:, :3, :] = torch.bmm(rot, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(rot, jacobian[:, 3:, :])
        jt = jacobian.transpose(1, 2)
        damping = (_IK_DLS_LAMBDA**2) * torch.eye(jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype)
        delta_q = (jt @ torch.inverse(jacobian @ jt + damping) @ pose_delta.unsqueeze(-1)).squeeze(-1)

        joint_pos = robot.data.joint_pos[:, self._arm_joint_ids] + delta_q
        limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if limits is not None:
            limits = limits[:, self._arm_joint_ids, :]
            joint_pos = torch.clamp(joint_pos, limits[..., 0], limits[..., 1])
        return torch.cat([joint_pos, gripper_cmd], dim=-1)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def phase_name(self) -> str:
        return self._phase_names[self._event % len(self._phase_names)]

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return _OBJECT_NAMES + BIN_NAMES
