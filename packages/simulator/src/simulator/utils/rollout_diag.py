"""Opt-in per-episode diagnostics for ``scripts/rollout.py`` (``ROLLOUT_DIAG=1``).

A success rate alone does not say *where* a policy fails. With ``ROLLOUT_DIAG=1`` the rollout adds a
``diagnostics`` object to each episode line of its JSONL log (readers ignore unknown keys) and prints a
one-line summary per episode:

* per tracked block: highest lift above its start height, closest approach of the gripper (``panda_hand``)
  to it, the first time it was inside the box, and whether it was inside the box at the end;
* how often the gripper command changed sign (grasp/release attempts);
* how long the arm had been still at the end of the episode (a frozen policy shows up here).

"Inside the box" uses the ranges of the task's ``success`` termination, so it is the evaluator's own test,
per block. ``ROLLOUT_DIAG_VIDEO`` (default 1) also writes ``<log stem>_ep<NNN>.mp4`` next to the log: the
policy cameras side by side at half resolution and ``ROLLOUT_DIAG_FPS`` (default 10) frames per second.

The state is read *before* each ``env.step``: an env that terminates is auto-reset inside the step, so the
state after its last step is already the next episode's. The "final" state is therefore one control step
(1/60 s) before the end.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

MOVE_EPS_RAD = 2e-3  # joint motion below this per control step counts as "still"


def _quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` (N, 3) by the inverse of ``quat`` (N, 4, w x y z)."""
    w, xyz = quat[:, :1], -quat[:, 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.cross(xyz, t, dim=-1)


class _Video:
    def __init__(self, path: Path, width: int, height: int, fps: int):
        import av

        self.path = path
        self.container = av.open(str(path), "w")
        for codec in ("libx264", "h264", "mpeg4"):
            try:
                self.stream = self.container.add_stream(codec, rate=fps)
                break
            except Exception:  # codec not in this PyAV build
                continue
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        if self.stream.codec_context.name in ("libx264", "h264"):
            self.stream.options = {"crf": "30", "preset": "veryfast"}

    def write(self, rgb: np.ndarray) -> None:
        import av

        for packet in self.stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class RolloutDiagnostics:
    def __init__(self, env, env_cfg, camera_keys: list[str], log_path: str | Path):
        self.scene = env.scene
        self.dt = float(env.step_dt)
        self.blocks = list(getattr(env_cfg, "tracked_object_names", []) or [])
        success = getattr(getattr(env_cfg, "terminations", None), "success", None)
        params = getattr(success, "params", {}) or {}
        self.box = params.get("storage_box_cfg").name if params.get("storage_box_cfg") is not None else None
        self.ranges = [params[k] for k in ("x_range", "y_range", "z_range")] if self.box else None
        robot = self.scene["robot"]
        self.robot = robot
        self.hand = robot.find_bodies("panda_hand")[0][0]
        self.cameras = camera_keys
        self.video = os.environ.get("ROLLOUT_DIAG_VIDEO", "1") == "1"
        self.fps = int(os.environ.get("ROLLOUT_DIAG_FPS", "10"))
        self.every = max(1, round(1.0 / (self.dt * self.fps)))
        self.log_path = Path(log_path)
        self.round_env_ids: list[int] = []

    # -- per round ----------------------------------------------------------------------------
    def start_round(self, first_episode: int, batch: int) -> None:
        n, b = batch, len(self.blocks)
        dev = self.robot.data.joint_pos.device
        self.batch, self.first_episode, self.step_i = batch, first_episode, 0
        self.start_z = torch.stack([self.scene[k].data.root_pos_w[:n, 2] for k in self.blocks], 1) if b else None
        self.max_lift = torch.zeros(n, b, device=dev)
        self.min_hand = torch.full((n, b), float("inf"), device=dev)
        self.first_in = torch.full((n, b), -1.0, device=dev)
        self.in_box = torch.zeros(n, b, dtype=torch.bool, device=dev)
        self.final_off = torch.zeros(n, b, 3, device=dev)
        self.toggles = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_grip = None
        self.last_q = None
        self.last_move = torch.zeros(n, device=dev)
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.videos = {}
        if self.video:
            for e in range(n):
                path = self.log_path.with_name(f"{self.log_path.stem}_ep{first_episode + e:03d}.mp4")
                self.videos[e] = None, path  # opened lazily: frame size is known at the first frame

    def observe(self, policy_obs: dict, actions: torch.Tensor, done_mask: torch.Tensor) -> None:
        """Record the state before ``env.step(actions)``; envs already done (``done_mask``) are frozen."""
        n = self.batch
        live = ~done_mask[:n]
        t = self.step_i * self.dt
        if self.blocks:
            hand = self.robot.data.body_pos_w[:n, self.hand]
            if self.box:
                box = self.scene[self.box].data
                box_pos, box_quat = box.root_pos_w[:n], box.root_quat_w[:n]
            for j, name in enumerate(self.blocks):
                pos = self.scene[name].data.root_pos_w[:n]
                lift = pos[:, 2] - self.start_z[:, j]
                dist = torch.linalg.norm(pos - hand, dim=-1)
                self.max_lift[:, j] = torch.where(live, torch.maximum(self.max_lift[:, j], lift), self.max_lift[:, j])
                self.min_hand[:, j] = torch.where(live, torch.minimum(self.min_hand[:, j], dist), self.min_hand[:, j])
                if self.box:
                    off = _quat_apply_inverse(box_quat, pos - box_pos)
                    inside = torch.ones(n, dtype=torch.bool, device=off.device)
                    for axis, (lo, hi) in enumerate(self.ranges):
                        inside &= (off[:, axis] > lo) & (off[:, axis] < hi)
                    self.in_box[:, j] = torch.where(live, inside, self.in_box[:, j])
                    self.final_off[live, j] = off[live]
                    newly = live & inside & (self.first_in[:, j] < 0)
                    self.first_in[newly, j] = t
        grip = torch.sign(actions[:n, -1])
        if self.last_grip is not None:
            self.toggles += (live & (grip != self.last_grip) & (self.last_grip != 0)).long()
        self.last_grip = grip
        q = self.robot.data.joint_pos[:n, :7]
        if self.last_q is not None:
            moved = live & ((q - self.last_q).abs().max(dim=-1).values > MOVE_EPS_RAD)
            self.last_move[moved] = t
        self.last_q = q.clone()
        self.steps += live.long()
        if self.videos and self.step_i % self.every == 0:
            frames = [policy_obs[k][:n, ::2, ::2, :3] for k in self.cameras if k in policy_obs]
            if frames:
                tiled = torch.cat(frames, dim=2).to(torch.uint8).cpu().numpy()
                for e in range(n):
                    if not bool(live[e]):
                        continue
                    video, path = self.videos[e]
                    if video is None:
                        h, w = tiled.shape[1:3]
                        video = _Video(path, w - w % 2, h - h % 2, self.fps)
                        self.videos[e] = video, path
                    video.write(np.ascontiguousarray(tiled[e, : video.stream.height, : video.stream.width]))
        self.step_i += 1

    def end_round(self, success_mask: torch.Tensor) -> list[dict]:
        out = []
        for e in range(self.batch):
            dur = float(self.steps[e]) * self.dt
            blocks = {}
            for j, name in enumerate(self.blocks):
                rec = {
                    "max_lift_m": round(float(self.max_lift[e, j]), 3),
                    "min_hand_dist_m": round(float(self.min_hand[e, j]), 3),
                    "in_box_at_end": bool(self.in_box[e, j]),
                    "first_in_box_s": round(float(self.first_in[e, j]), 2) if self.first_in[e, j] >= 0 else None,
                }
                if self.box:
                    rec["box_frame_offset_at_end"] = [round(float(v), 3) for v in self.final_off[e, j]]
                blocks[name] = rec
            rec = {
                "duration_s": round(dur, 2),
                "blocks_in_box_at_end": sum(b["in_box_at_end"] for b in blocks.values()),
                "blocks_ever_in_box": sum(b["first_in_box_s"] is not None for b in blocks.values()),
                "blocks_lifted_5cm": sum(b["max_lift_m"] >= 0.05 for b in blocks.values()),
                "gripper_sign_changes": int(self.toggles[e]),
                "still_at_end_s": round(max(0.0, dur - float(self.last_move[e])), 2),
                "blocks": blocks,
            }
            entry = self.videos.get(e)
            if entry:
                video, path = entry
                if video is not None:
                    video.close()
                    rec["video"] = path.name
            out.append(rec)
            status = "succeeded" if bool(success_mask[e]) else "failed"
            parts = [
                f"{name.split('_')[0]}: lift {b['max_lift_m']:.2f} m, hand {b['min_hand_dist_m']:.2f} m, "
                + ("in box" if b["in_box_at_end"] else f"in box @{b['first_in_box_s']}s then out" if b["first_in_box_s"] is not None else "not in box")
                for name, b in blocks.items()
            ]
            print(
                f"[rollout-diag] episode {self.first_episode + e} {status} after {rec['duration_s']} s; "
                f"gripper sign changes {rec['gripper_sign_changes']}; still for the last {rec['still_at_end_s']} s | "
                + " | ".join(parts),
                flush=True,
            )
        self.videos = {}
        return out
