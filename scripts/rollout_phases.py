"""Ground-truth stage routing and rule-based recovery for green-block collection."""

from collections import deque
from dataclasses import dataclass
import math

import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import block_in_box


@dataclass(frozen=True)
class PhaseThresholds:
    xy: float = 0.02
    approach_height: tuple[float, float] = (0.04, 0.12)
    tilt_degrees: float = 25.0
    lift: float = 0.05
    hold_distance: float = 0.08
    relative_drift: float = 0.012
    settled_speed: float = 0.025
    joint_margin: float = 0.10
    stable_steps: int = 12
    phase_timeout: int = 600
    descent_stall_steps: int = 12
    descent_stall_range: float = 0.001
    scripted_rim_clearance: float = 0.08
    release_inset: float = 0.02


def approach_alignment(relative, direction, gap, thresholds):
    """Measure alignment in the same world frame for rollout and recording."""
    dx, dy, dz = relative[0].tolist()
    xy = math.hypot(dx, dy)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -direction[0, 2].item()))))
    height = -dz
    aligned = (
        xy < thresholds.xy
        and thresholds.approach_height[0] <= height <= thresholds.approach_height[1]
        and gap >= 0.06
        and tilt <= thresholds.tilt_degrees
    )
    return aligned, xy, height, tilt, dx, dy


def descent_stalled(heights, thresholds):
    return (
        len(heights) == thresholds.descent_stall_steps + 1
        and max(heights) - min(heights) < thresholds.descent_stall_range
    )


def green_box_release_alignment(env, params, *, block_name="green_block"):
    """Measure block position in the box frame using the recording release gate."""
    box = env.scene[params["storage_box_cfg"].name].data
    block = env.scene[params[f"{block_name}_cfg"].name].data
    x, y, z = quat_apply_inverse(box.root_quat_w, block.root_pos_w - box.root_pos_w)[0].tolist()
    x_min, x_max = params["x_range"]
    y_min, y_max = params["y_range"]
    clearance = z - params["z_range"][1]
    return x_min < x < x_max and y_min < y < y_max and clearance > 0, x, y, clearance


class GreenBlockPhases:
    def __init__(
        self, env, policies, box_terms, thresholds=PhaseThresholds(), test_phase=None,
        stop_after_grasp=False, scripted_grasp=False, scripted_release=False,
        block_name="green_block", xy_predictor=None, ready_predictor=None, ready_threshold=0.8,
    ):
        self.env = env
        self.block_name = block_name
        self.xy_predictor = xy_predictor
        self.ready_predictor = ready_predictor
        self.ready_threshold = ready_threshold
        self.block = env.scene[block_name]
        self.block_label = block_name.replace("_", " ")
        self.policies = policies
        self.box_terms = box_terms
        self.cfg = thresholds
        self.test_phase = test_phase
        self.stop_after_grasp = stop_after_grasp
        self.scripted_grasp = scripted_grasp
        self.scripted_release = scripted_release
        self.robot = env.scene["robot"]
        self.hand_id = self.robot.body_names.index("panda_hand")
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", ik_method="dls"),
            num_envs=1, device=env.device,
        )

    def reset(self):
        self.phase = "approach"
        self.initial_height = self.block.data.root_pos_w[0, 2].item()
        self.phase_steps = self.stable = self.retries = 0
        self.succeeded = self.failed = False
        self.last_gripper = 1.0
        self.grasp_height = None
        self.relative_anchor = None
        self.retry_grasp = False
        self.retreat_position = self.retreat_rotation = None
        for policy in self.policies.values():
            policy.reset()

    def start_scripted_descent(self, hand, block_height, reason):
        self.grasp_height = block_height
        self.descent_heights = deque(maxlen=self.cfg.descent_stall_steps + 1)
        self.scripted_descend_position = hand[:, :3].clone()
        self.scripted_rotation = hand[:, 3:].clone()
        self._change("scripted-descend", reason)

    def begin_test(self, gripper):
        self.phase = self.test_phase
        self.last_gripper = gripper
        if self.phase == "grasp":
            self.grasp_height = self.block.data.root_pos_w[0, 2].item()
        elif self.phase == "place":
            self.grasp_height = self.initial_height
            robot_joints = self.robot.data.joint_pos[0]
            hand = self.robot.data.body_link_pose_w[:, self.hand_id]
            tip = hand[:, :3] + 0.1034 * quat_apply(
                hand[:, 3:], hand.new_tensor([[0., 0., 1.]])
            )
            block = self.block.data.root_pos_w
            if not (
                gripper < 0 and robot_joints[7:9].sum().item() > 0.002
                and (block - tip).norm().item() < self.cfg.hold_distance
                and block[0, 2].item() - self.initial_height >= self.cfg.lift
            ):
                self.failed = True
                print("[phases] invalid Place test start: expert prefix did not hold a lifted block", flush=True)
        print(f"[phases] testing {self.phase} in isolation", flush=True)

    def _change(self, phase, reason):
        if self.stop_after_grasp and self.phase == "grasp" and phase == "place":
            self.succeeded = True
            print(f"[phases] grasp complete: {reason}", flush=True)
            return
        print(f"[phases] {self.phase} -> {phase}: {reason}", flush=True)
        if self.test_phase and self.phase == self.test_phase and phase in ("approach", "grasp", "place"):
            self.succeeded = True
            return
        self.phase = phase
        self.phase_steps = self.stable = 0
        self.relative_anchor = None
        if phase in self.policies:
            self.policies[phase].reset()

    def _stable(self, condition):
        self.stable = self.stable + 1 if condition else 0
        return self.stable >= self.cfg.stable_steps

    def _hold(self, q, gripper):
        return torch.cat((q, q.new_full((1, 1), gripper)), dim=1)

    def _recover(self, reason, hand, possible_payload, *, return_home=False):
        self.retries += 1
        if not self.policies or self.test_phase or self.retries > 3 or possible_payload:
            self.failed = True
            print(f"[phases] stopped while holding posture: {reason}", flush=True)
            return
        self.return_home = return_home
        self.retreat_position = hand[:, :3].clone()
        self.retreat_position[:, 2] += 0.10
        self.retreat_rotation = hand[:, 3:].clone()
        self._change("recover-lift", reason)

    def _inside_box(self):
        p = self.box_terms
        return bool(block_in_box(
            self.env, p[f"{self.block_name}_cfg"], p["storage_box_cfg"],
            p["x_range"], p["y_range"], p["z_range"],
        )[0])

    def _hand_target(self, q, hand, target_position, target_rotation, limits):
        """Rate-limit IK in the world frame for the fixed-base Franka."""
        jac = self.robot.root_physx_view.get_jacobians()[:, self.hand_id - 1, :, :7]
        self.ik.set_command(torch.cat((target_position, target_rotation), dim=1))
        target = self.ik.compute(hand[:, :3], hand[:, 3:], jac, q)
        target = torch.clamp(target, limits[..., 0], limits[..., 1])
        return q + (target - q).clamp(-0.02, 0.02)

    def _fingers_touch_table(self):
        return any(
            bool((sensor.data.force_matrix_w.norm(dim=-1) > 0.5).any())
            for side in ("left", "right")
            if (sensor := self.env.scene.sensors.get(f"{side}_finger_table_contact")) is not None
        )

    def _scripted_grasp_action(self, q, hand, tip, block_height, holding, possible_payload, limits):
        if self.phase in ("scripted-descend", "scripted-close") and not possible_payload:
            if self._fingers_touch_table():
                self.last_gripper = 1.0
                self._recover("finger contact with table before grasp; retry Approach", hand, False)
                return self._hold(q, self.last_gripper)

        if self.phase == "scripted-descend":
            self.last_gripper = 1.0
            # Each interval between samples had a downward Cartesian command.
            self.descent_heights.append(tip[0, 2].item())
            if not descent_stalled(self.descent_heights, self.cfg):
                if self.phase_steps >= 180:
                    self._recover("descent timed out without a stall; retry Approach", hand, False)
                    return self._hold(q, self.last_gripper)
                target = self.scripted_descend_position.clone()
                target[:, 2] = hand[:, 2] - 0.015
                return self._hold(
                    self._hand_target(q, hand, target, self.scripted_rotation, limits),
                    self.last_gripper,
                )
            self.scripted_hold_joints = q.clone()
            self._change("scripted-close", "downward command stalled; checking grasp")

        self.last_gripper = -1.0
        if self.phase == "scripted-close":
            if self.phase_steps < 24:
                return self._hold(self.scripted_hold_joints, self.last_gripper)
            if not holding:
                self._recover("empty grasp; retry Approach", hand, possible_payload)
                return self._hold(q, self.last_gripper)
        box = self.env.scene[self.box_terms["storage_box_cfg"].name].data
        rim_offset = hand.new_tensor([[0.0, 0.0, self.box_terms["z_range"][1]]])
        rim = box.root_pos_w + quat_apply(box.root_quat_w, rim_offset)
        clearance = block_height - rim[0, 2].item()
        required_clearance = self.cfg.scripted_rim_clearance
        if self.phase == "scripted-close":
            self.scripted_lift_position = hand[:, :3].clone()
            self.scripted_lift_start_z = hand[0, 2].item()
            self.scripted_lift_position[:, 2] += max(0.20, required_clearance - clearance + 0.03)
            self._change("scripted-lift", f"checking lift to {required_clearance * 100:g} cm above box rim")

        block_rise = block_height - self.grasp_height
        lifted = holding and clearance >= required_clearance and block_rise >= self.cfg.lift
        if self._stable(lifted):
            detail = f"{self.block_label} {clearance * 100:.1f} cm above box rim"
            if self.scripted_release:
                self._change("place", detail)
            else:
                self.succeeded = True
                print(f"[phases] grasp complete: {detail}", flush=True)
            return self._hold(q, self.last_gripper)

        hand_rise = hand[0, 2].item() - self.scripted_lift_start_z
        missed_lift = hand_rise >= 0.04 and block_rise < 0.015
        if missed_lift or self.phase_steps >= 180:
            # An object still near the closed fingers and above the table may be held.
            # Keep it closed if the lift is incomplete rather than dropping it during recovery.
            may_be_held = possible_payload and block_rise >= 0.015
            self._recover("block did not lift above the rim; retry Approach", hand, may_be_held)
            return self._hold(q, self.last_gripper)

        target_position = self.scripted_lift_position.clone()
        target_position[:, 2] = torch.minimum(target_position[:, 2], hand[:, 2] + 0.025)
        target = self._hand_target(q, hand, target_position, self.scripted_rotation, limits)
        return self._hold(target, self.last_gripper)

    def get_action(self, obs):
        q = self.robot.data.joint_pos[:, :7]
        if self.failed:
            return self._hold(q, self.last_gripper)
        hand = self.robot.data.body_link_pose_w[:, self.hand_id]
        direction = quat_apply(hand[:, 3:], hand.new_tensor([[0., 0., 1.]]))
        tip = hand[:, :3] + 0.1034 * direction
        block = self.block.data
        relative = block.root_pos_w - tip
        height = block.root_pos_w[0, 2].item()
        distance = relative.norm().item()
        gap = self.robot.data.joint_pos[0, 7:9].sum().item()
        near = distance < self.cfg.hold_distance
        # Err on the side of keeping the fingers closed when an object might be held.
        holding = self.last_gripper < 0 and near and gap > 0.002
        possible_payload = holding or (
            self.last_gripper < 0 and near and self.grasp_height is not None
            and height > self.grasp_height + 0.02
        )
        settled = block.root_lin_vel_w.norm().item() < self.cfg.settled_speed
        limits = self.robot.data.soft_joint_pos_limits[:, :7]
        margin = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
        near_limit = bool((margin < self.cfg.joint_margin).any())
        self.phase_steps += 1

        if self.phase == "approach":
            aligned, xy_error, vertical, tilt, _, _ = approach_alignment(
                relative, direction, gap, self.cfg
            )
            xy_source = "measured XY"
            gate_detail = None
            if self.ready_predictor is not None:
                score = self.ready_predictor(obs)
                self.stable = self.stable + 1 if math.isfinite(score) and score >= self.ready_threshold else 0
                ready_to_descend = self.stable >= 3
                gate_detail = f"ready-to-descend score={score:.3f} (need >={self.ready_threshold:g}; stable {self.stable}/3)"
                if self.phase_steps == 1 or self.phase_steps % 60 == 0:
                    print(f"[phases] {self.block_label}: {gate_detail}", flush=True)
            elif self.xy_predictor is not None:
                xy_error = self.xy_predictor(obs)
                xy_source = "predicted XY"
                self.stable = self.stable + 1 if math.isfinite(xy_error) and xy_error < self.cfg.xy else 0
                ready_to_descend = self.stable >= 3
                if self.phase_steps == 1 or self.phase_steps % 60 == 0:
                    print(f"[phases] {self.block_label}: {xy_source}={xy_error * 100:.2f} cm", flush=True)
            else:
                ready_to_descend = xy_error < self.cfg.xy
            if gate_detail is None:
                gate_detail = f"{xy_source}={xy_error * 100:.2f} cm (need <{self.cfg.xy * 100:g})"
            if self.scripted_grasp and ready_to_descend:
                self.start_scripted_descent(
                    hand, height, f"{gate_detail}; descend with open fingers"
                )
            elif near_limit or self.phase_steps > self.cfg.phase_timeout:
                joint = int(margin[0].argmin()) + 1
                reason = f"J{joint} near joint limit" if near_limit else "approach alignment timeout"
                detail = (
                    f"{reason}; step={self.phase_steps}; "
                    f"{gate_detail}; "
                    f"height={vertical * 100:.1f} cm (need "
                    f"{self.cfg.approach_height[0] * 100:g}-{self.cfg.approach_height[1] * 100:g}); "
                    f"finger gap={gap * 100:.1f} cm (need >=6); "
                    f"tilt={tilt:.1f} deg (need <={self.cfg.tilt_degrees:g}); "
                    f"J{joint} margin={margin[0, joint - 1].item():.3f} rad "
                    f"(need >={self.cfg.joint_margin:g}); "
                    f"stable={self.stable}/{self.cfg.stable_steps}"
                )
                self._recover(detail, hand, possible_payload, return_home=near_limit)
            elif self.ready_predictor is None and self.xy_predictor is None and self._stable(aligned):
                self.grasp_height = height
                self._change("grasp", f"open fingers aligned above {self.block_label}")

        elif self.phase == "grasp":
            lifted = holding and height - self.grasp_height >= self.cfg.lift
            if lifted:
                if self.relative_anchor is None:
                    self.relative_anchor = relative.clone()
                stable = (relative - self.relative_anchor).norm().item() <= self.cfg.relative_drift
                if not stable:
                    self.relative_anchor = relative.clone()
            else:
                self.relative_anchor = None
                stable = False
            if near_limit:
                self._recover("joint limit during grasp", hand, possible_payload, return_home=True)
            elif self._stable(lifted and stable):
                self._change("place", "block lifted with stable relative position")
            elif self.last_gripper < 0 and gap < 0.002 and self.phase_steps > self.cfg.stable_steps:
                self._recover("empty grasp", hand, possible_payload)
            elif self.phase_steps > self.cfg.phase_timeout:
                if holding:
                    self._recover("grasp timeout with possible payload", hand, possible_payload)
                elif relative[0, :2].norm().item() < self.cfg.xy:
                    self._recover("descent timeout", hand, possible_payload)
                    self.retry_grasp = True
                else:
                    self._recover("grasp timeout after alignment drift", hand, possible_payload)

        elif self.phase == "place" and self.scripted_release:
            _, x, y, clearance = green_box_release_alignment(
                self.env, self.box_terms, block_name=self.block_name
            )
            x_min, x_max = self.box_terms["x_range"]
            y_min, y_max = self.box_terms["y_range"]
            margin = min(x - x_min, x_max - x, y - y_min, y_max - y)
            above_floor = clearance + self.box_terms["z_range"][1] > self.box_terms["z_range"][0]
            if holding and margin >= self.cfg.release_inset and above_floor:
                self.release_joints = q.clone()
                location = "over box opening" if clearance > 0 else "inside box"
                self._change(
                    "scripted-release",
                    f"block center {location}; edge margin={margin * 100:.1f} cm; opening gripper",
                )
            elif near_limit or self.phase_steps > self.cfg.phase_timeout:
                self._recover(
                    f"Place did not reach the release area; edge margin={margin * 100:.1f} cm "
                    f"(need >={self.cfg.release_inset * 100:g}); rim clearance={clearance * 100:.1f} cm",
                    hand, possible_payload, return_home=near_limit,
                )
            elif not holding and not near and settled:
                self._recover("block dropped during Place", hand, possible_payload)

        elif self.phase == "place":
            inside = self._inside_box()
            if self._stable(inside and settled and self.last_gripper >= 0 and gap >= 0.06):
                self.succeeded = True
            elif near_limit or self.phase_steps > self.cfg.phase_timeout:
                self._recover("place limit or timeout", hand, possible_payload, return_home=near_limit)
            elif not near and not inside and settled:
                self._recover("block dropped before placement", hand, possible_payload)

        if self.failed or self.succeeded:
            return self._hold(q, self.last_gripper)

        if self.phase in ("scripted-descend", "scripted-close", "scripted-lift"):
            return self._scripted_grasp_action(q, hand, tip, height, holding, possible_payload, limits)

        if self.phase == "scripted-release":
            self.last_gripper = 1.0
            if self._stable(self._inside_box() and settled and gap >= 0.06):
                self.succeeded = True
                print(f"[phases] place complete: {self.block_label} settled inside the box", flush=True)
            elif self.phase_steps >= 120:
                self.failed = True
                print("[phases] release ended without a stable block inside the box", flush=True)
            return self._hold(self.release_joints, self.last_gripper)

        if self.phase == "recover-lift":
            if self.phase_steps > 120:
                self.failed = True
                print("[phases] vertical retreat did not clear; holding posture", flush=True)
                return self._hold(q, self.last_gripper)
            if hand[0, 2] >= self.retreat_position[0, 2] - 0.015:
                if self.return_home:
                    self.home_clearance = tip[0, 2].item() - 0.03
                    self._change("recover-home", "vertical clearance reached")
                else:
                    retry_grasp = getattr(self, "retry_grasp", False)
                    self.retry_grasp = False
                    self._change("grasp" if retry_grasp else "approach", "vertical retreat completed")
            else:
                target = self._hand_target(q, hand, self.retreat_position, self.retreat_rotation, limits)
                self.last_gripper = 1.0
                return self._hold(target, self.last_gripper)

        if self.phase == "recover-home":
            if tip[0, 2].item() < self.home_clearance or self.phase_steps > 240:
                self.failed = True
                print("[phases] home retreat lost clearance or timed out; holding posture", flush=True)
                return self._hold(q, self.last_gripper)
            # Nominal task home, independent of a replay that overwrote the reset pose.
            home = q.new_tensor([[0., -math.pi / 4, 0., -3 * math.pi / 4, 0., math.pi / 2, math.pi / 4]])
            if (home - q).abs().max().item() > 0.04:
                target = q + (home - q).clamp(-0.012, 0.012)
                # Reject a proposed joint step if FK predicts loss of tool clearance.
                from rollout_trajectory import franka_hand_pose
                base = self.robot.data.root_link_pose_w[0].cpu().numpy()
                pos, orientation = franka_hand_pose(target[0].cpu().numpy(), base)
                if (pos + orientation.apply([0., 0., 0.1034]))[2] < self.home_clearance:
                    self.failed = True
                    print("[phases] predicted home path loses tool clearance; holding posture", flush=True)
                    return self._hold(q, self.last_gripper)
                return self._hold(target, 1.0)
            self._change("approach", "nominal home reached")

        action = self.policies[self.phase].get_action(obs)
        if self.scripted_release and self.phase == "place":
            # These demonstrations end before release, so keep the fingers closed during transport.
            action = self._hold(action[:, :7], -1.0)
        self.last_gripper = action[0, 7].item()
        return action


class MixedBlockPhases:
    """Run the three block controllers in one episode and verify all placements."""

    def __init__(self, controllers):
        self.controllers = controllers

    @property
    def block_name(self):
        return self.controllers[self.index].block_name

    def reset(self):
        self.index = 0
        self.succeeded = self.failed = False
        self.controllers[0].reset()

    def get_action(self, obs):
        controller = self.controllers[self.index]
        action = controller.get_action(obs)
        self.failed = controller.failed
        if controller.succeeded:
            if self.index + 1 == len(self.controllers):
                self.succeeded = all(stage._inside_box() for stage in self.controllers)
                self.failed = not self.succeeded
                print(f"[phases] All three blocks in basket: {self.succeeded}", flush=True)
            else:
                self.index += 1
                self.controllers[self.index].reset()
                print(f"[phases] Next target: {self.block_name}", flush=True)
        return action
