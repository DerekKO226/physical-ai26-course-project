"""Collect keyboard corrections from states reached by a running policy."""

import signal
import traceback

import numpy as np

import torch
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
from leisaac.enhance.managers import EnhanceDatasetExportMode
from simulator.devices import FrankaKeyboard
from simulator.utils.lerobot_recorder import LeRobotRecorderManager


class CorrectionRecorder(LeRobotRecorderManager):
    """Buffer only the steps executed under human control."""

    enabled = False

    def __init__(self, cfg, dataset_cfg, env):
        super().__init__(cfg, dataset_cfg, env)
        # The camera stream is already running at takeover.
        self._skip_frames = 0

    def record_pre_step(self):
        if self.enabled:
            super().record_pre_step()

    def record_post_step(self):
        if self.enabled:
            super().record_post_step()

    def record_post_physics_decimation_step(self):
        if self.enabled:
            super().record_post_physics_decimation_step()

    def accept(self):
        previously_saved = self._dataset_file_handler.get_num_episodes()
        self.set_success_to_episodes(
            [0], torch.ones((1, 1), dtype=torch.bool, device=self._env.device)
        )
        self.export_episodes([0])
        return self._dataset_file_handler.get_num_episodes() > previously_saved

    @property
    def saved_count(self):
        return self._dataset_file_handler.get_num_episodes()


def front_motion_axes(camera_quat, base_quat):
    """Return screen-right, away-from-camera and up axes in the robot base frame."""
    axes = torch.eye(3, dtype=camera_quat.dtype, device=camera_quat.device)
    right, forward = quat_apply(camera_quat.expand(2, -1), axes[[0, 2]])
    right, forward = right.clone(), forward.clone()
    right[2] = forward[2] = 0
    directions = torch.stack((right, forward, axes[2]))
    lengths = directions.norm(dim=1, keepdim=True)
    if (lengths < 1e-6).any():
        raise ValueError("Front camera must have a horizontal right and viewing direction")
    return quat_apply_inverse(base_quat.expand(3, -1), directions / lengths)


class InterventionKeyboard(FrankaKeyboard):
    _takeover_joints = None

    def __init__(self, env, *, frame, invert_motion=False):
        self.motion_frame = frame
        super().__init__(env, frame="base" if frame in ("front", "wrist") else frame)
        if frame == "front":
            camera_quat = env.scene.sensors["front"].data.quat_w_ros[0]
            base_quat = self.robot_asset.data.root_quat_w[0]
            right, forward, up = front_motion_axes(camera_quat, base_quat).detach().cpu().numpy()
            for positive, negative, direction in (
                ("D", "A", right), ("W", "S", forward), ("J", "K", up)
            ):
                self._POSE_KEY_DELTAS[positive][:3] = self.pos_sensitivity * direction
                self._POSE_KEY_DELTAS[negative][:3] = -self.pos_sensitivity * direction

        if frame == "wrist":
            # ROS optical coordinates: right (+X), down (+Y), depth (+Z).
            for positive, negative, direction in (
                ("D", "A", (1., 0., 0.)),
                ("W", "S", (0., -1., 0.)),
                ("J", "K", (0., 0., 1.)),
            ):
                self._POSE_KEY_DELTAS[positive][:3] = self.pos_sensitivity * np.array(direction)
                self._POSE_KEY_DELTAS[negative][:3] = -self._POSE_KEY_DELTAS[positive][:3]

        if invert_motion:
            for key in ("W", "A", "S", "D", "J", "K"):
                self._POSE_KEY_DELTAS[key][:3] *= -1

    def _motion_deltas_in_base(self, delta):
        if self.motion_frame != "wrist":
            return super()._motion_deltas_in_base(delta)

        camera_quat = self.env.scene.sensors["wrist"].data.quat_w_ros
        base_quat = self.robot_asset.data.root_quat_w
        return tuple(
            quat_apply_inverse(base_quat, quat_apply(camera_quat, vector))
            for vector in (delta[:, :3], delta[:, 3:6])
        )

    def place_at_sampled_start(self, obs, app, interrupted):
        """Move the open gripper to a sampled tabletop start before recording."""
        robot = self.robot_asset
        base_quat = robot.data.root_quat_w
        base_pos = robot.data.root_pos_w
        initial_hand, rotation = self._ee_pose_b()
        world_rotation = robot.data.body_quat_w[:, self._body_idx]
        tip_offset = quat_apply(world_rotation, initial_hand.new_tensor([[0., 0., 0.1034]]))
        # Sample the task's working side of the tabletop, including near the box.
        height_ranges = ((0.41, 0.50), (0.50, 0.67), (0.67, 0.88))
        band = int(torch.randint(len(height_ranges), (), device=self.env.device).item())
        z_min, z_max = height_ranges[band]
        low = initial_hand.new_tensor([[3.08, 0.78, z_min]])
        high = initial_hand.new_tensor([[3.55, 1.04, z_max]])
        for _ in range(24):
            tip_world = self.env.scene.env_origins + low + torch.rand_like(low) * (high - low)
            if tip_world[0, 2] - self.env.scene.env_origins[0, 2] >= 0.55:
                break
            box = self.env.scene["storage_box"].data
            box_offset = quat_apply_inverse(box.root_quat_w, tip_world - box.root_pos_w)
            near_box = box_offset[0, 0].abs() < 0.21 and box_offset[0, 1].abs() < 0.17
            near_block = any(
                (self.env.scene[name].data.root_pos_w[:, :2] - tip_world[:, :2]).norm().item() < 0.09
                for name in self.env.cfg.tracked_object_names
            )
            if not near_box and not near_block:
                break
        else:
            print("[intervention] No clear low start; using current hand pose", flush=True)
            return obs
        goal_world = tip_world - tip_offset
        initial_world = base_pos + quat_apply(base_quat, initial_hand)
        safe_transfer_z = self.env.scene.env_origins[:, 2:3] + 0.60 - tip_offset[:, 2:3]
        transfer_z = torch.maximum(initial_world[:, 2:3], safe_transfer_z)
        waypoints = (
            ("lift", torch.cat((initial_world[:, :2], transfer_z), dim=1)),
            ("transfer", torch.cat((goal_world[:, :2], transfer_z), dim=1)),
            ("final height", goal_world),
        )
        self._ik.reset()
        limits = robot.data.soft_joint_pos_limits[:, self._arm_joint_ids]
        for stage, waypoint in waypoints:
            goal = quat_apply_inverse(base_quat, waypoint - base_pos)
            for _ in range(180):
                if interrupted() or not app.is_running():
                    return obs
                position, orientation = self._ee_pose_b()
                offset = goal - position
                error = offset.norm().item()
                if error < 0.018:
                    break
                target_position = position + offset * min(1.0, 0.03 / error)
                self._ik.set_command(torch.cat((target_position, rotation), dim=1))
                q = robot.data.joint_pos[:, self._arm_joint_ids]
                target = self._ik.compute(position, orientation, self._jacobian_b(), q)
                target = target.clamp(limits[..., 0], limits[..., 1])
                target = q + (target - q).clamp(-0.015, 0.015)
                obs, _, _, _, _ = self.env.step(torch.cat((target, q.new_ones((1, 1))), dim=1))
            else:
                print(
                    f"[intervention] Start IK timed out during {stage}; "
                    f"position error={error * 100:.1f} cm; using current hand pose",
                    flush=True,
                )
                return obs
        print(f"[intervention] Sampled fingertip start XYZ: {tip_world[0].tolist()}", flush=True)
        return obs

    def begin(self, gripper):
        self.reset()
        self._takeover_joints = (
            self.robot_asset.data.joint_pos[0, self._arm_joint_ids].detach().cpu().numpy().copy()
        )
        self._delta_action[6] = -1.0 if gripper < 0 else 1.0
        self._started = True
        self._reset_state = False

    def get_device_state(self):
        if self._takeover_joints is not None:
            if not self._delta_action[:6].any():
                # A gripper-only command should not change the arm posture.
                return np.append(self._takeover_joints, self._delta_action[6])
            # The inherited IK seeds its target from the current end-effector pose.
            self._takeover_joints = None
        return super().get_device_state()

    def stop(self):
        self.reset()
        self._takeover_joints = None
        self._started = False
        self._reset_state = False


def green_lift_status(env, initial_height, gripper):
    green = env.scene["green_block"].data.root_pos_w[0]
    robot = env.scene["robot"]
    hand = robot.data.body_link_pose_w[0, robot.body_names.index("panda_hand")]
    tip = hand[:3] + quat_apply(hand[3:], hand.new_tensor([0.0, 0.0, 0.10]))
    rise = green[2].item() - initial_height
    distance = torch.linalg.vector_norm(green - tip).item()
    detail = (
        f"green lift={rise * 100:.1f} cm (need >=4.0), "
        f"tip distance={distance * 100:.1f} cm (need <8.0), "
        f"gripper={'closed' if gripper < 0 else 'open'} (need closed)"
    )
    return gripper < 0 and rise >= 0.04 and distance < 0.08, detail


def green_in_box_status(env, success_term, gripper):
    from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import block_in_box

    params = success_term.params
    inside = bool(block_in_box(
        env, params["green_block_cfg"], params["storage_box_cfg"],
        params["x_range"], params["y_range"], params["z_range"],
    )[0])
    released = gripper >= 0
    return inside and released, (
        f"green in box={inside} (need True), gripper open={released} (need True)"
    )


def green_over_box_status(env, success_term, gripper):
    from rollout_phases import green_box_release_alignment

    params = success_term.params
    above_box, x, y, clearance = green_box_release_alignment(env, params)
    x_min, x_max = params["x_range"]
    y_min, y_max = params["y_range"]
    ready = above_box and gripper < 0
    return ready, (
        f"box-local X={x * 100:+.1f} cm (need {x_min * 100:.1f} to {x_max * 100:.1f}), "
        f"Y={y * 100:+.1f} cm (need {y_min * 100:.1f} to {y_max * 100:.1f}), "
        f"above rim={clearance * 100:+.1f} cm (need >0), "
        f"gripper={'closed' if gripper < 0 else 'open'} (need closed)"
    )


def release_green_into_box(env, success_term, rate_limiter, keep_running):
    """Hold measured arm joints, open the fingers, and verify the drop."""
    joints = env.scene["robot"].data.joint_pos[:, :7]
    action = torch.cat((joints, joints.new_ones((1, 1))), dim=1)
    green = env.scene[success_term.params["green_block_cfg"].name].data
    settled_steps = 0
    for _ in range(120):
        if not keep_running():
            break
        env.step(action)
        inside, _ = green_in_box_status(env, success_term, gripper=1.0)
        settled = green.root_lin_vel_w[0].norm().item() < 0.025
        settled_steps = settled_steps + 1 if inside and settled else 0
        if settled_steps >= 12:
            return True
        rate_limiter.sleep(env)
    return False


class ApproachRecordingHUD:
    """Show the same alignment measurements used by the Approach detector."""

    def __init__(self, env, *, xy_only=False, block="green_block", xy=0.02):
        import omni.ui as ui
        from rollout_phases import PhaseThresholds

        self.thresholds = PhaseThresholds(xy=xy)
        self.robot = env.scene["robot"]
        self.hand_id = self.robot.body_names.index("panda_hand")
        self.block = env.scene[block]
        self.use_cylinder_axis = block == "blue_block" and xy_only
        if self.use_cylinder_axis:
            default_quat = self.block.data.default_root_state[:, 3:7]
            world_x = default_quat.new_tensor([[1.0, 0.0, 0.0]])
            self.cylinder_axis_local = quat_apply_inverse(default_quat, world_x)

            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(self.block.root_physx_view.prim_paths[0])
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            if bounds.IsEmpty():
                raise ValueError(f"Cannot measure cylinder length for {prim.GetPath()}")
            low = default_quat.new_tensor(tuple(bounds.GetMin()))
            high = default_quat.new_tensor(tuple(bounds.GetMax()))
            axis = self.cylinder_axis_local[0]
            self.cylinder_axial_bounds = (
                (torch.where(axis >= 0, low, high) * axis).sum().item(),
                (torch.where(axis >= 0, high, low) * axis).sum().item(),
            )
        self.xy_only = xy_only
        self.xy_ready = False
        self.stable = 0
        self.detail = ""
        self.window = ui.Window(f"{block} alignment", width=365, height=170)
        with self.window.frame:
            with ui.VStack(spacing=5):
                self.xy_label = ui.Label("", style={"font_size": 23})
                self.details_label = ui.Label("")
                self.status_label = ui.Label("")

    def update(self, recording):
        from rollout_phases import approach_alignment

        hand = self.robot.data.body_link_pose_w[:, self.hand_id]
        direction = quat_apply(hand[:, 3:], hand.new_tensor([[0.0, 0.0, 1.0]]))
        tip = hand[:, :3] + 0.1034 * direction
        relative = self.block.data.root_pos_w - tip
        gap = self.robot.data.joint_pos[0, 7:9].sum().item()
        aligned, xy, height, tilt, dx, dy = approach_alignment(
            relative, direction, gap, self.thresholds
        )
        limits = self.robot.data.soft_joint_pos_limits[0, :7]
        q = self.robot.data.joint_pos[0, :7]
        margin = torch.minimum(q - limits[:, 0], limits[:, 1] - q).min().item()
        aligned = aligned and margin >= self.thresholds.joint_margin
        self.xy_ready = recording and xy < self.thresholds.xy
        need = self.thresholds.stable_steps
        self.stable = min(self.stable + 1, need) if recording and aligned else 0
        target_cm = self.thresholds.xy * 100
        self.xy_label.text = f"XY error  {xy * 100:.2f} cm  (target < {target_cm:g})"
        offset = f"World dX {dx * 100:+.1f} / dY {dy * 100:+.1f} cm"
        if self.use_cylinder_axis:
            axis = quat_apply(self.block.data.root_quat_w, self.cylinder_axis_local)[0, :2]
            axis_length = axis.norm().item()
            if axis_length >= 0.5:
                ux, uy = (axis / axis_length).tolist()
                # dx/dy point from the tip to the block origin.
                along = -(dx * ux + dy * uy)
                across = abs(-dx * uy + dy * ux)
                low, high = (end * axis_length for end in self.cylinder_axial_bounds)
                self.xy_ready = recording and low <= along <= high and across < self.thresholds.xy
                self.xy_label.text = f"Along {along * 100:+.2f} / Across {across * 100:.2f} cm"
                self.details_label.text = offset
                self.detail = (
                    f"Length range [{low * 100:+.2f}, {high * 100:+.2f}] cm | "
                    f"Across < {target_cm:g} cm"
                )
                self.status_label.text = (
                    "Ready: N saves" if self.ready else
                    self.detail if recording else "Press B to start recording"
                )
                return
            # A near-vertical cylinder uses a radial tolerance.
            target_cm = 2.0
            self.xy_ready = recording and xy < target_cm / 100
            self.xy_label.text = f"XY error  {xy * 100:.2f} cm  (target < {target_cm:g})"
        if self.xy_only:
            self.details_label.text = offset
            self.status_label.text = (
                "Ready: N saves" if self.ready else
                f"Move to XY < {target_cm:g} cm" if recording else "Press B to start recording"
            )
            self.detail = f"XY={xy * 100:.2f} cm (need <{target_cm:.2f})"
            return
        self.details_label.text = (
            f"{offset}\n"
            f"Height {height * 100:.1f} cm (4-12) | Fingers {gap * 100:.1f} cm (>=6)\n"
            f"Tilt {tilt:.1f} deg (<=25) | Joint margin {margin:.2f} rad (>=0.10)"
        )
        self.status_label.text = (
            "Ready: N saves approach" if self.ready
            else f"Hold alignment {self.stable}/{need}" if recording
            else "Press B to start recording"
        )
        self.detail = (
            f"XY={xy * 100:.1f} cm, height={height * 100:.1f} cm, "
            f"gap={gap * 100:.1f} cm, tilt={tilt:.1f} deg, "
            f"joint margin={margin:.3f} rad, stable={self.stable}/{need}"
        )

    @property
    def ready(self):
        return self.xy_ready if self.xy_only else self.stable >= self.thresholds.stable_steps


def block_height_above_rim(block_position, box_position, box_quaternion, rim_height):
    rim_offset = box_position.new_tensor([0.0, 0.0, rim_height])
    rim_position = box_position + quat_apply(box_quaternion, rim_offset)
    return (block_position[2] - rim_position[2]).item()


class GraspHeightHUD:
    """Show the green block's root height relative to the center of the box rim."""

    def __init__(self, env, success_term):
        import omni.ui as ui

        params = success_term.params
        self.box = env.scene[params["storage_box_cfg"].name]
        self.green = env.scene[params["green_block_cfg"].name]
        self.rim_height = params["z_range"][1]
        self.ready = False
        self.detail = ""
        self.window = ui.Window("Green block vs. box rim", width=365, height=120)
        with self.window.frame:
            with ui.VStack(spacing=5):
                self.height_label = ui.Label("", style={"font_size": 22})
                self.status_label = ui.Label("")

    def update(self, recording):
        box = self.box.data
        height_cm = 100 * block_height_above_rim(
            self.green.data.root_pos_w[0], box.root_pos_w[0],
            box.root_quat_w[0], self.rim_height,
        )
        self.ready = recording and height_cm > 0
        self.detail = f"green minus box rim={height_cm:+.2f} cm (need >0)"
        self.height_label.text = f"Green minus box rim: {height_cm:+.2f} cm"
        self.status_label.text = (
            "Ready: N saves grasp" if self.ready else
            "Lift green above the box rim" if recording else "Press B to start recording"
        )


def vary_approach_start(env, hold, box_terms, target_name):
    """Prepare a candidate scene before the unrecorded settling steps."""
    from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

    names = tuple(
        name for name in env.cfg.tracked_object_names if name != target_name
    )
    selection = int(torch.randint(4, (), device=env.device).item())
    inside = tuple(name for i, name in enumerate(names) if selection & (1 << i))
    box = env.scene[box_terms["storage_box_cfg"].name].data
    for name, x in zip(inside, (-0.07, 0.07) if len(inside) == 2 else (0.0,)):
        block = env.scene[name]
        offset = hold.new_tensor([[x, 0., box_terms["z_range"][1] + 0.03]])
        position = box.root_pos_w + quat_apply(box.root_quat_w, offset)
        block.write_root_pose_to_sim(torch.cat((position, block.data.root_quat_w), dim=-1))
        block.write_root_velocity_to_sim(hold.new_zeros((1, 6)))

    target = env.scene[target_name]
    angles = hold.new_tensor([[0., 0.], [90., 0.], [180., 0.], [270., 0.], [0., 90.], [0., 270.]])
    roll, pitch = angles[torch.randint(len(angles), (), device=env.device)].deg2rad().unbind()
    yaw = (torch.rand((), device=env.device) * 2 - 1) * torch.pi
    zero = torch.zeros_like(yaw)
    tilt = quat_from_euler_xyz(roll[None], pitch[None], zero[None])
    spin = quat_from_euler_xyz(zero[None], zero[None], yaw[None])
    rotation = quat_mul(spin, quat_mul(target.data.root_quat_w, tilt))
    position = target.data.root_pos_w.clone()
    position[:, 2] += 0.06
    target.write_root_pose_to_sim(torch.cat((position, rotation), dim=-1))
    target.write_root_velocity_to_sim(hold.new_zeros((1, 6)))

    return inside


def run_interventions(env, obs, policy, instruction, rate_limiter, app, args, success_term):
    """Run the policy until B, then accept only corrections that meet the goal."""
    keyboard = InterventionKeyboard(
        env, frame=args.intervention_frame, invert_motion=args.intervention_invert_motion
    )
    inversion = " (translation reversed)" if args.intervention_invert_motion else ""
    print(f"[intervention] Keyboard motion frame: {args.intervention_frame}{inversion}", flush=True)
    xy_only = args.intervention_goal == "green-xy"
    hud = (
        ApproachRecordingHUD(
            env, xy_only=xy_only, block=args.approach_block or "green_block",
            xy=0.02,
        )
        if args.intervention_goal in ("green-xy", "green-align") else None
    )
    if args.intervention_goal == "green-above-box":
        hud = GraspHeightHUD(env, success_term)
    minimum_steps = 1 if xy_only and not args.approach_block else 16
    requested = None

    def request_save():
        nonlocal requested
        requested = "save"

    def request_discard():
        nonlocal requested
        requested = "discard"

    keyboard.add_callback("N", request_save)
    keyboard.add_callback("R", request_discard)
    interrupted = False

    def stop_on_sigint(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    env.cfg.recorders.dataset_export_mode = (
        EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME
        if args.intervention_resume
        else DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    )
    recorder = CorrectionRecorder(
        env.cfg.recorders,
        LeRobotDatasetCfg(repo_id=args.intervention_repo_id, fps=60),
        env,
    )
    env.recorder_manager = recorder
    previous_handler = signal.signal(signal.SIGINT, stop_on_sigint)
    invalid_starts = 0

    try:
        print("[intervention] B: take over | N: save successful correction | R: discard/reset", flush=True)
        with torch.inference_mode():
            while app.is_running() and not interrupted and recorder.saved_count < args.intervention_demos:
                if policy is not None:
                    policy.reset()
                keyboard.stop()
                if args.approach_block:
                    # Let the rotated block settle before the first recorded observation.
                    hold = env.scene["robot"].data.joint_pos[:, :8].clone()
                    hold[:, 7] = 1.0
                    recorder.enabled = False
                    if args.approach_varied:
                        inside = vary_approach_start(env, hold, success_term.params, args.approach_block)
                    for _ in range(90 if args.approach_varied else 60):
                        if interrupted or not app.is_running():
                            break
                        obs, _, _, _, _ = env.step(hold)
                    requested = None
                    if args.approach_varied and not interrupted and app.is_running():
                        from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import block_in_box

                        obs = keyboard.place_at_sampled_start(obs, app, lambda: interrupted)
                        if interrupted or not app.is_running():
                            break
                        requested = None
                        box = success_term.params
                        actual = tuple(
                            name for name in env.cfg.tracked_object_names
                            if bool(block_in_box(
                                env, box[f"{name}_cfg"], box["storage_box_cfg"],
                                box["x_range"], box["y_range"], box["z_range"],
                            )[0])
                        )
                        if actual != inside:
                            invalid_starts += 1
                            if invalid_starts >= 12:
                                raise RuntimeError("Could not settle the requested basket contents after 12 resets")
                            print(f"[intervention] Basket contents {actual} did not match {inside}; resetting", flush=True)
                            obs, _ = env.reset()
                            continue
                        invalid_starts = 0
                        print(f"[intervention] Basket contents: {', '.join(actual) or 'empty'}", flush=True)
                initial_height = env.scene["green_block"].data.root_pos_w[0, 2].item()
                last_gripper = 1.0 if obs["policy"]["joint_pos"][0, 7:9].sum() >= 0.04 else -1.0
                manual_steps = 0
                grasp_hold_action = None
                recorder.enabled = False
                if hud is not None:
                    hud.update(recording=False)
                if policy is None:
                    print("[intervention] Reconstructed pose ready. Press B to start manual recording.", flush=True)
                elif args.intervention_after_grasp:
                    print("[intervention] Running Approach and Grasp. Wait until the lift is ready, then press B.", flush=True)
                else:
                    print("[intervention] Diffusion has control. Press B when a correction is needed.", flush=True)

                while app.is_running() and not interrupted:
                    if requested is not None:
                        operation, requested = requested, None
                        if operation == "discard":
                            print("[intervention] Discarding unsaved correction.", flush=True)
                            break
                        if not recorder.enabled:
                            print("[intervention] Press B to take over before saving.", flush=True)
                            keyboard.stop()
                            continue
                        if hud is not None:
                            succeeded, detail = hud.ready, hud.detail
                        elif args.intervention_goal == "green-lift":
                            succeeded, detail = green_lift_status(env, initial_height, last_gripper)
                        elif args.intervention_goal == "green-over-box-release":
                            succeeded, detail = green_over_box_status(env, success_term, last_gripper)
                        elif args.intervention_goal == "green-in-box":
                            succeeded, detail = green_in_box_status(env, success_term, last_gripper)
                        else:
                            succeeded = bool(success_term.func(env, **success_term.params)[0])
                            detail = f"three blocks in box: {succeeded}"
                        if not succeeded or manual_steps < minimum_steps:
                            print(
                                f"[intervention] Save skipped: {detail}; "
                                f"manual steps={manual_steps} (need >={minimum_steps}).",
                                flush=True,
                            )
                            keyboard.begin(last_gripper)
                            continue
                        if args.intervention_goal == "green-over-box-release":
                            recorder.enabled = False
                            print("[intervention] Above box. Releasing green block automatically.", flush=True)
                            if not release_green_into_box(
                                env, success_term, rate_limiter,
                                lambda: app.is_running() and not interrupted and requested is None,
                            ):
                                print("[intervention] Drop did not settle inside the box; demonstration not saved.", flush=True)
                                requested = None
                                break
                        if recorder.accept():
                            print(f"[intervention] Saved {recorder.saved_count}/{args.intervention_demos} corrections.", flush=True)
                        break

                    if keyboard.started and not recorder.enabled:
                        if args.intervention_after_grasp and grasp_hold_action is None:
                            keyboard.stop()
                            print("[intervention] Too early: wait for Place recording ready, then press B again.", flush=True)
                        else:
                            keyboard.begin(last_gripper)
                            if policy is not None:
                                policy.reset()
                            recorder.enabled = True
                            print("[intervention] Manual control. Recording human actions.", flush=True)

                    first_manual_step = recorder.enabled and manual_steps == 0
                    if recorder.enabled:
                        if first_manual_step:
                            print("[intervention] Computing first keyboard action.", flush=True)
                        actions = keyboard.advance()
                        manual_steps += 1
                    elif policy is None:
                        env.render()
                        rate_limiter.sleep(env)
                        continue
                    elif grasp_hold_action is not None:
                        still_held, detail = green_lift_status(env, initial_height, last_gripper)
                        if not still_held:
                            print(f"[intervention] Payload lost before takeover; restarting: {detail}", flush=True)
                            break
                        actions = grasp_hold_action
                    else:
                        policy_obs = {**obs["policy"], "task_description": instruction()}
                        actions = policy.get_action(policy_obs).to(env.device)
                        if args.intervention_after_grasp:
                            if policy.failed:
                                print("[intervention] Automatic grasp failed; resetting without saving.", flush=True)
                                break
                            if policy.succeeded:
                                grasp_hold_action = actions.clone()
                                print("[intervention] Place recording ready. Press B to take over.", flush=True)
                    if first_manual_step:
                        before = env.scene["robot"].data.joint_pos[0, :7].clone()
                        target_change = (actions[0, :7] - before).abs().max().item()
                        print(f"[intervention] First arm target change: {target_change:.4f} rad.", flush=True)
                    obs, _, _, _, _ = env.step(actions)
                    if first_manual_step:
                        after = env.scene["robot"].data.joint_pos[0, :7]
                        measured_change = (after - before).abs().max().item()
                        print(
                            f"[intervention] First manual step recorded; measured arm change: {measured_change:.4f} rad.",
                            flush=True,
                        )
                    last_gripper = actions[0, 7].item()
                    if hud is not None:
                        hud.update(recording=recorder.enabled)
                    rate_limiter.sleep(env)

                recorder.enabled = False
                if app.is_running() and not interrupted and recorder.saved_count < args.intervention_demos:
                    obs, _ = env.reset()
    except Exception:
        # Kit shutdown can exit before the outer rollout handler prints the traceback.
        traceback.print_exc()
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        try:
            recorder.finalize()
        finally:
            env.close()
    app.close()
