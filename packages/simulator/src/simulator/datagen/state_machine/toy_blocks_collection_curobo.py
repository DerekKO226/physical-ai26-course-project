"""cuRobo-planned variant of the Franka toy-blocks-collection state machine.

The long transit moves (start/retreat -> above the next block, and lifted
block -> above the storage box) are planned with cuRobo ``MotionGen`` as
collision-free joint-space trajectories against the table and the storage-box
walls. The short vertical moves (approach, grasp, lift, lower, release) keep the
differential-IK controller of :class:`ToyBlocksCollectionStateMachine`. When a
plan fails, that phase falls back to the IK controller as well.

Success is judged with the task's own success term (``toys_in_box``), the same
check that rollout uses, so only episodes that the evaluation would count as
successful are recorded.
"""

from __future__ import annotations

import os

import torch
from isaaclab.utils.math import quat_inv, quat_apply, quat_mul

from simulator.datagen.state_machine.toy_blocks_collection import (
    _DROP_XY_OFFSET_PER_OBJECT,
    _GRASP_YAW_OFFSET_PER_OBJECT,
    _GRIPPER_CLOSE,
    _GRIPPER_OPEN,
    _HOVER_Z_OFFSET,
    _LIFT_Z_OFFSET,
    _OBJECT_NAMES,
    _PHASE_DURATIONS_PER_OBJECT,
    _PHASES_PER_OBJECT,
    _STORAGE_BOX_NAME,
    ToyBlocksCollectionStateMachine,
    _yaw_from_quat_wxyz,
)

# Phases (within one block's cycle) that are planned with cuRobo.
_PLANNED_PHASES = tuple(int(p) for p in os.environ.get("CUROBO_PLANNED_PHASES", "0,4").split(",") if p)
# Steps to hold the last waypoint so the arm settles before the next phase.
_SETTLE_STEPS = 50
# < 1 slows the time-optimal cuRobo trajectory down; slower transit keeps the
# held block in the gripper and is easier for the policy to imitate.
_TIME_DILATION = 0.5
_MAX_PLAN_ATTEMPTS = 5
# Gripper yaw jitter (rad) per object, replacing the base range (-0.15, 0.15).
_YAW_JITTER_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": tuple(float(v) for v in os.environ.get("CUROBO_GREEN_YAW_JITTER", "-0.15,0.0").split(",")),
}
# Obstacle geometry in the world frame, relative to the env origin.
_TABLE_TOP_Z = 0.364
_TABLE_THICKNESS = 0.04
# Table slab: keep a gap in front of the robot base, whose links sit below the table top.
_TABLE_X_RANGE = (2.55, 4.05)
_TABLE_Y_MIN_FROM_ROBOT = 0.22
_TABLE_Y_MAX = 1.85
# Storage box outer size along world x / y (the box is yawed by 90 degrees) and height.
_BOX_SIZE_X = 0.209
_BOX_SIZE_Y = 0.296
_BOX_HEIGHT = 0.109
_BOX_WALL = 0.012


def _official_success(env) -> torch.Tensor:
    """The task's success term, evaluated now: (num_envs,) bool.

    Read from a fresh TerminationsCfg, because generate.py replaces the live
    success term with its own recorder trigger.
    """
    from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import TerminationsCfg

    term = TerminationsCfg().success
    return term.func(env, **term.params).bool()


class CuroboToyBlocksCollectionStateMachine(ToyBlocksCollectionStateMachine):
    """Toy-blocks state machine whose transit moves are cuRobo motion plans."""

    def __init__(self) -> None:
        super().__init__()
        self._motion_gen = None
        self._curobo = None
        self._plan: torch.Tensor | None = None  # (num_envs, T, 7) joint targets in sim joint order
        self._plan_event: int = -1
        self._num_plans = 0
        self._num_plan_failures = 0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        super().setup(env)
        self._env = env
        self._init_curobo(env)

    def _init_curobo(self, env) -> None:
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import Cuboid, WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

        self._curobo = {"Pose": Pose, "JointState": JointState, "PlanConfig": MotionGenPlanConfig}
        tensor_args = TensorDeviceType(device=torch.device(env.device))
        self._tensor_args = tensor_args

        robot = env.scene["robot"]
        origin = env.scene.env_origins[0]
        root_pos = (robot.data.root_pos_w[0] - origin).detach().cpu()
        root_quat = robot.data.root_quat_w[0].detach().cpu()
        box_pos = (env.scene[_STORAGE_BOX_NAME].data.root_pos_w[0] - origin).detach().cpu()

        def to_base(pos_xyz) -> list[float]:
            p = torch.tensor(pos_xyz, dtype=torch.float32) - root_pos
            p_b = quat_apply(quat_inv(root_quat).unsqueeze(0), p.unsqueeze(0))[0]
            return p_b.tolist()

        # Cuboids are axis-aligned in the world, so their orientation in the base frame is the
        # inverse of the base rotation and their dims stay the world extents.
        q_inv = quat_inv(root_quat).tolist()

        def cuboid(name, center_w, dims_w) -> Cuboid:
            return Cuboid(name=name, pose=to_base(center_w) + q_inv, dims=list(dims_w))

        y_min = float(root_pos[1]) + _TABLE_Y_MIN_FROM_ROBOT
        obstacles = [
            cuboid(
                "table",
                [sum(_TABLE_X_RANGE) / 2, (y_min + _TABLE_Y_MAX) / 2, _TABLE_TOP_Z - _TABLE_THICKNESS / 2],
                [_TABLE_X_RANGE[1] - _TABLE_X_RANGE[0], _TABLE_Y_MAX - y_min, _TABLE_THICKNESS],
            )
        ]
        bx, by, bz = float(box_pos[0]), float(box_pos[1]), float(box_pos[2])
        zc = bz + _BOX_HEIGHT / 2
        for sign in (-1.0, 1.0):
            obstacles.append(cuboid(
                f"box_wall_x{int(sign)}",
                [bx + sign * (_BOX_SIZE_X - _BOX_WALL) / 2, by, zc],
                [_BOX_WALL, _BOX_SIZE_Y, _BOX_HEIGHT],
            ))
            obstacles.append(cuboid(
                f"box_wall_y{int(sign)}",
                [bx, by + sign * (_BOX_SIZE_Y - _BOX_WALL) / 2, zc],
                [_BOX_SIZE_X, _BOX_WALL, _BOX_HEIGHT],
            ))
        world = WorldConfig(cuboid=obstacles)

        cfg = MotionGenConfig.load_from_robot_config(
            "franka.yml",
            world,
            tensor_args,
            interpolation_dt=float(env.step_dt),
            use_cuda_graph=True,
            # The world is cuboids only; the mesh checker also needs warp.torch, which warp 1.18 dropped.
            collision_checker_type=CollisionCheckerType.PRIMITIVE,
        )
        self._motion_gen = MotionGen(cfg)
        with torch.inference_mode(False), torch.enable_grad():
            self._motion_gen.warmup()
        self._curobo_joint_names = list(self._motion_gen.kinematics.joint_names)
        print(f"[cuRobo] MotionGen ready, {len(obstacles)} obstacles, dt={env.step_dt:.4f}s")

    # ------------------------------------------------------------------
    # Success
    # ------------------------------------------------------------------

    def success_mask(self, env) -> torch.Tensor:
        official = _official_success(env)
        loose = super().success_mask(env)
        box = env.scene[_STORAGE_BOX_NAME]
        for i in range(env.num_envs):
            parts = []
            for name in _OBJECT_NAMES:
                rel = env.scene[name].data.root_pos_w[i] - box.data.root_pos_w[i]
                off = quat_apply(quat_inv(box.data.root_quat_w[i : i + 1]), rel.unsqueeze(0))[0]
                parts.append(f"{name}=({off[0]:+.3f},{off[1]:+.3f},{off[2]:+.3f})")
            print(f"[cuRobo] env {i} official={bool(official[i])} loose={bool(loose[i])} "
                  f"plans {self._num_plans - self._num_plan_failures}/{self._num_plans} | " + " ".join(parts))
        return official

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def get_action(self, env) -> torch.Tensor:
        phase = self._event % _PHASES_PER_OBJECT
        if phase in _PLANNED_PHASES:
            env.scene["robot"].write_joint_damping_to_sim(damping=10.0)
            if self._plan_event != self._event:
                self._plan_event = self._event
                self._plan = self._plan_transit(env, phase)
            # After the plan ends, the IK controller aligns the hand to the exact hover pose the
            # IK-only machine uses (cuRobo's panda_hand frame lands a few cm off it).
            if self._plan is not None and self._step_count < self._plan.shape[1]:
                idx = self._step_count
                gripper = _GRIPPER_OPEN if phase == 0 else _GRIPPER_CLOSE
                grip = torch.full((env.num_envs, 1), gripper, device=env.device)
                return torch.cat([self._plan[:, idx, :], grip], dim=-1)
        return super().get_action(env)

    def _gripper_down_quat_w(self, obj_quat_w, num_envs, device, dtype, yaw_offset: float = 0.0):
        # Bridge grasps miss when the random yaw jitter is positive (fingers hit the arch and push
        # it away), so its jitter is drawn from a narrower range.
        obj_name = _OBJECT_NAMES[self._current_object_idx]
        if obj_name in _YAW_JITTER_PER_OBJECT and (
            self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs
        ):
            lo, hi = _YAW_JITTER_PER_OBJECT[obj_name]
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(lo, hi)
            self._gripper_down_yaw_w = (base_yaw + yaw_offset + self._gripper_down_yaw_offset_w).clone()
            print(f"[cuRobo][dbg] {obj_name} yaw jitter {self._gripper_down_yaw_offset_w[0]:+.3f}")
        return super()._gripper_down_quat_w(obj_quat_w, num_envs, device, dtype, yaw_offset=yaw_offset)

    def _transit_goal_w(self, env, phase: int) -> tuple[torch.Tensor, torch.Tensor]:
        obj_name = _OBJECT_NAMES[self._current_object_idx]
        obj = env.scene[obj_name]
        quat_w = self._gripper_down_quat_w(
            obj.data.root_quat_w, env.num_envs, env.device, obj.data.root_quat_w.dtype,
            yaw_offset=_GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0),
        )
        if phase == 0:
            pos_w = obj.data.root_pos_w.clone()
            pos_w[:, 2] += _HOVER_Z_OFFSET
        else:
            pos_w = env.scene[_STORAGE_BOX_NAME].data.root_pos_w.clone()
            dx, dy = _DROP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
            pos_w[:, 0] += dx
            pos_w[:, 1] += dy
            pos_w[:, 2] += _LIFT_Z_OFFSET
        return pos_w, quat_w

    def _plan_transit(self, env, phase: int) -> torch.Tensor | None:
        robot = env.scene["robot"]
        Pose, JointState, PlanConfig = (self._curobo[k] for k in ("Pose", "JointState", "PlanConfig"))
        with torch.inference_mode(False), torch.enable_grad():
            goal_pos_w, goal_quat_w = (t.clone() for t in self._transit_goal_w(env, phase))
            root_pos_w = robot.data.root_pos_w.clone()
            root_quat_inv = quat_inv(robot.data.root_quat_w.clone())
            goal_pos_b = quat_apply(root_quat_inv, goal_pos_w - root_pos_w)
            goal_quat_b = quat_mul(root_quat_inv, goal_quat_w)
            q_now = robot.data.joint_pos[:, self._arm_joint_ids].clone()

            plans = []
            for i in range(env.num_envs):
                self._num_plans += 1
                start = JointState.from_position(
                    q_now[i : i + 1].to(**self._tensor_args.as_torch_dict()),
                    joint_names=self._curobo_joint_names,
                )
                goal = Pose(
                    position=goal_pos_b[i : i + 1].to(**self._tensor_args.as_torch_dict()),
                    quaternion=goal_quat_b[i : i + 1].to(**self._tensor_args.as_torch_dict()),
                )
                result = self._motion_gen.plan_single(
                    start, goal,
                    PlanConfig(max_attempts=_MAX_PLAN_ATTEMPTS, time_dilation_factor=_TIME_DILATION),
                )
                if not bool(result.success.item()):
                    self._num_plan_failures += 1
                    print(f"[cuRobo] plan failed (env {i}, phase {phase}): {result.status}; "
                          f"failures {self._num_plan_failures}/{self._num_plans}")
                    return None
                plans.append(result.get_interpolated_plan().position.to(env.device))

        length = max(p.shape[0] for p in plans)
        padded = torch.stack(
            [torch.cat([p, p[-1:].expand(length - p.shape[0], -1)], dim=0) for p in plans]
        )
        # The phase lasts as long as the slowest env's trajectory plus settling.
        self._events_dt[self._event] = length + _SETTLE_STEPS
        return padded.clone()

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        env = getattr(self, "_env", None)
        if (
            env is not None
            and not self._episode_done
            and self._current_object_idx == 0
            and self._step_count + 1 >= self._events_dt[self._event]
        ):
            robot = env.scene["robot"]
            obj = env.scene[_OBJECT_NAMES[0]]
            ee = self._ee_pos_w(robot)[0]
            p = obj.data.root_pos_w[0]
            fingers = robot.data.joint_pos[0, -2:].sum()
            q = robot.data.joint_pos[0, self._arm_joint_ids]
            print(f"[cuRobo][dbg] phase {self._event} end: ee-obj=({ee[0]-p[0]:+.3f},{ee[1]-p[1]:+.3f},{ee[2]-p[2]:+.3f}) "
                  f"obj_z={p[2]:.3f} fingers={fingers:.3f} q={[round(float(x), 2) for x in q]}")
        super().advance()

    def reset(self) -> None:
        super().reset()
        self._events_dt = list(_PHASE_DURATIONS_PER_OBJECT) * len(_OBJECT_NAMES)
        self._plan = None
        self._plan_event = -1
