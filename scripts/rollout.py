# Synchronous LeRobot rollout script for LeIsaac.
# Derived partially from upstream LeIsaac
# `scripts/evaluation/policy_inference.py`
# (https://github.com/LightwheelAI/leisaac/blob/main/scripts/evaluation/policy_inference.py
# @ SHA 6b933e80786a69eb27d47503d11725c9c846566e), trimmed to local LeRobot
# inference and extended with a dual-viewport setup, a debug shape printer,
# and an in-process LeRobotSyncPolicy.

"""Run local LeRobot policy inference in the same process as Isaac Sim."""

"""Launch Isaac Sim Simulator first."""
import json as _json
import multiprocessing
from pathlib import Path as _Path


# Fields that newer LeRobot adds at training time but the inference-side
# LeRobot installed in the worker image doesn't accept. They're all
# training-only (LoRA, torch.compile, image-preproc) and safe to strip
# from the checkpoint's config.json before from_pretrained() reads it.
# Extend whenever draccus.utils.DecodingError surfaces a new field.
_LEROBOT_INCOMPAT_CONFIG_FIELDS: tuple[str, ...] = (
    "use_peft",
    "resize_shape",
    "crop_ratio",
    "compile_model",
    "compile_mode",
)


def _patch_lerobot_config(checkpoint_dir: str) -> None:
    """Strip known-incompatible fields from <checkpoint>/config.json.

    Idempotent — running twice is fine. Errors are swallowed; if config.json
    is missing or unreadable the original from_pretrained call will still
    surface a helpful message.
    """
    cfg_path = _Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        with cfg_path.open("r") as f:
            cfg = _json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[rollout] config.json read skipped: {exc}", flush=True)
        return
    stripped = [k for k in _LEROBOT_INCOMPAT_CONFIG_FIELDS if k in cfg]
    if not stripped:
        return
    for k in stripped:
        cfg.pop(k, None)
    try:
        with cfg_path.open("w") as f:
            _json.dump(cfg, f, indent=2)
        print(
            f"[rollout] stripped LeRobot-incompatible config fields: {stripped}",
            flush=True,
        )
    except OSError as exc:
        print(f"[rollout] config.json patch skipped: {exc}", flush=True)




if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

POLICY_TYPES = [
    "lerobot-diffusion",
    "lerobot-act",
    "lerobot-smolvla",
    "lerobot-pi0",
    "lerobot-pi05",
    "lerobot-vqbet",
    "lerobot-tdmpc",
    "lerobot-sac",
    "lerobot-groot",
    "lerobot-xvla",
]

parser = argparse.ArgumentParser(
    description="Evaluate a local LeRobot checkpoint in the Isaac Lab simulation."
)
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Task Gym id, evaluation .py file, or module:Class reference.",
)
parser.add_argument(
    "--step_hz",
    type=int,
    default=60,
    help="Upper limit of the environment stepping rate in Hz; 0 = no limit (simulated time does not depend on it).",
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Seed of the global object-position, lighting, and instruction/reference sequence; keep fixed to replicate results.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Episode timeout in seconds. Defaults to the task's episode_length_s (the graded value for eval files).",
)
parser.add_argument(
    "--eval_rounds",
    type=int,
    default=0,
    help=(
        "Number of evaluation rounds. 0 means don't add time out termination, policy will run until success or manual"
        " reset."
    ),
)
parser.add_argument(
    "--policy_type",
    type=str,
    required=True,
    choices=POLICY_TYPES,
    help="Local LeRobot policy type: lerobot-<type>, where <type> is the --policy.type used in training.",
)
parser.add_argument(
    "--policy_action_horizon",
    type=int,
    default=None,
    help=(
        "Number of actions executed per policy inference. Overrides n_action_steps of the checkpoint;"
        " defaults to the checkpoint value."
    ),
)
parser.add_argument(
    "--policy_language_instruction",
    type=str,
    default=None,
    help="Language instruction of the policy.",
)
parser.add_argument(
    "--policy_checkpoint_path",
    type=str,
    required=True,
    help="Path to the local LeRobot checkpoint.",
)
parser.add_argument(
    "--debug_policy_shapes",
    action="store_true",
    help="Print observation and action tensor shapes around each local LeRobot inference call.",
)
parser.add_argument(
    "--state_sorting_target",
    action="store_true",
    help=(
        "Toy Blocks Color Sorting: append each block's target bin (one-hot, names target.<block>.<bin>, from"
        " env.sorting_target_bin) to observation.state, for checkpoints trained on"
        " scripts/advanced/add_sorting_target_state.py datasets."
    ),
)
parser.add_argument(
    "--visual_sorting_target",
    default=None,
    metavar="MODEL_NPZ",
    help=(
        "Toy Blocks Color Sorting, Visual-CST: like --state_sorting_target, but each block's target bin is read from"
        " the front camera with scripts/advanced/visual_sorting_target.py (model file from its fit command), voted"
        " over the first steps of each round. The true assignment is only logged (progress.visual_*)."
    ),
)
parser.add_argument(
    "--matcher_target",
    default=None,
    metavar="CKPT",
    help=(
        "Toy Blocks Color Sorting: like --state_sorting_target, but each block's target bin comes from the learned"
        " color matcher (scripts/advanced/color_matcher.py) on the front camera: a color_matcher.py checkpoint (.pt)"
        " or a train_act_match.py policy checkpoint dir (model.matcher.* weights). The true assignment is only"
        " logged (progress.matcher_*)."
    ),
)
parser.add_argument(
    "--matcher_soft",
    action="store_true",
    help="With --matcher_target: feed the soft assignment (ColorMatcher.soft_target, train_act_match.py) instead of the one-hot.",
)
parser.add_argument(
    "--matcher_per_block",
    action="store_true",
    help=(
        "With --matcher_target: every block picks its bin on its own (ColorMatcher.block_target) instead of the best"
        " one-block-per-bin assignment; for the same-color evaluation, where two blocks belong in one bin."
    ),
)
parser.add_argument(
    "--visual_debug_dir",
    default=None,
    help=(
        "With --visual_sorting_target: save the front image of the first VisualSortingTarget.IMAGE_STEPS policy steps"
        " of every episode as PNG under this dir (<episode>_s<step>.png). The per-step readings of the first"
        " LOG_STEPS steps are always logged (progress.visual_steps)."
    ),
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help=(
        "Number of environments to simulate in parallel. Each round evaluates this many"
        " episodes concurrently; the policy is batched across envs and reset between rounds."
    ),
)
parser.add_argument(
    "--trace_dir",
    type=str,
    default=None,
    help=(
        "Write a per-step trace of every round (actions, robot and object states, policy inference steps)"
        " as <trace_dir>/round_<n>.npz plus meta.json, for offline analysis of the policy's motion."
    ),
)
parser.add_argument(
    "--trace_image_every",
    type=int,
    default=0,
    help="With --trace_dir: also store the policy's camera images every N steps, downsampled (0 = no images).",
)
parser.add_argument(
    "--video_dir",
    type=str,
    default=None,
    help=(
        "Write one mp4 per episode to <video_dir>/ep<index>_<success|timeout>.mp4: the policy's camera images side"
        " by side (full resolution), with the episode time, recorded every --video_every steps."
    ),
)
parser.add_argument(
    "--video_every",
    type=int,
    default=2,
    help="With --video_dir: keep every N-th step (2 at 60 Hz = 30 fps, plays in real time).",
)
parser.add_argument(
    "--render_on_demand",
    type=int,
    default=0,
    help=(
        "Speed option, off by default (0): render the cameras only in the last N env steps before each policy"
        " inference instead of every step. Needs an action queue (not temporal ensembling), --step_hz 0 and no trace"
        " images. Images come from N consecutive rendered frames, as with every-step rendering; check with --render_check."
    ),
)
parser.add_argument(
    "--rerender_on_reset",
    type=int,
    default=None,
    help=(
        "Override num_rerenders_on_reset (default: 5, set by the course fix 99327bf). With 0 the cameras are not"
        " rendered after a reset, so the first inference of every round sees the last frame of the previous round;"
        " N > 0 renders N times after each reset."
    ),
)
parser.add_argument(
    "--render_check",
    type=int,
    default=0,
    help=(
        "Image check for --render_on_demand: at the first N inferences, render the unchanged scene 8 more times and"
        " print how far the camera images move from the image the policy got (0 = off); with --render_on_demand also"
        " halfway through each chunk, where the image is stale (a control that should change). The extra renders change"
        " later frames' render history, so use it in a short check run, not an evaluation."
    ),
)
parser.add_argument(
    "--render_check_round_start",
    action="store_true",
    help=(
        "Run the --render_check measurement at the first inference of every round (where the cameras may still hold"
        " the previous round's last frame), in addition to the --render_check count. For short check runs only."
    ),
)
parser.add_argument(
    "--profile_steps",
    type=int,
    default=0,
    help=(
        "Speed check: after 100 warm-up steps, time physics, rendering, observations and the policy for this many"
        " steps, print the breakdown and stop (0 = off). Synchronizes CUDA around each part, so it runs a bit slower."
    ),
)


AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import inspect
import math
import os
import time
import traceback
from typing import Any

import omni.ui as ui
import omni.kit.app
import omni.kit.viewport.utility as vp_util

import carb
import gymnasium as gym
import numpy as np
import omni
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import Camera
from isaaclab_tasks.utils import parse_env_cfg
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES


import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from simulator import FRANKA_JOINT_NAMES
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors


def setup_dual_viewports():
    """Setup dual viewports: wrist camera view and front camera view."""
    perspective_path = "/World/envs/env_0/Robot/panda_hand/wrist"

    # Get main viewport window
    v1_window = ui.Workspace.get_window("Viewport")
    if not v1_window:
        print("Error: Main viewport window not found")
        return

    v1_api = vp_util.get_viewport_from_window_name("Viewport")
    if v1_api:
        v1_api.camera_path = perspective_path

    # Get or create secondary viewport window
    v2_window = ui.Workspace.get_window("Viewport 2")
    if not v2_window:
        v2_window = vp_util.create_viewport_window("Viewport 2")
        # Important: Wait for UI to register the new window
        omni.kit.app.get_app().update()  # Synchronous frame update

    v2_api = vp_util.get_viewport_from_window_name("Viewport 2")
    if v2_api:
        v2_api.camera_path = "/World/envs/env_0/front_camera"

    # Ensure both windows exist before docking
    if v1_window and v2_window:
        # Wait for UI to stabilize before docking
        omni.kit.app.get_app().update()

        # Attempt docking with error handling
        try:
            v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
            print("Viewports docked: [Viewport (Persp)] | [Viewport 2 (Camera)]")
        except Exception as e:
            print(f"Docking failed: {str(e)}")
            # Alternative docking approach if direct docking fails
            try:
                # Try docking after another frame
                omni.kit.app.get_app().update()
                v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
                print("Viewports docked on second attempt")
            except Exception as e2:
                print(f"Second docking attempt failed: {str(e2)}")
    else:
        print("Error: Could not find one or both viewport windows for docking.")


def render_check(env, step: int, cameras: dict) -> None:
    """--render_check: render the unchanged scene 8 more times; print each camera's change from the current image.

    The change after the extra renders shows how much a camera image depends on the frames rendered before it
    (temporal anti-aliasing and denoising history) rather than on the scene state alone.
    """
    first = {name: cam.data.output["rgb"][..., :3].float().clone() for name, cam in cameras.items()}
    diffs = {name: [] for name in cameras}
    for _ in range(8):
        env.sim.render()
        for name, cam in cameras.items():
            # update() only re-reads the renderer for envs whose camera is outdated, which a zero time step never
            # makes it (update_period > 0): without this the check reads the same buffer every time.
            cam._is_outdated[:] = True
            cam.update(0.0, force_recompute=True)
            diffs[name].append((cam.data.output["rgb"][..., :3].float() - first[name]).abs())
    for name in cameras:
        means = " ".join(f"{d.mean().item():.2f}" for d in diffs[name])
        last = diffs[name][-1]
        print(f"[render_check] step {step} {name:6s} mean |diff| after 1..8 extra renders: {means}"
              f" | after 8: max {last.max().item():.0f}, pixels >8: {(last.amax(dim=-1) > 8).float().mean().item() * 100:.2f}%",
              flush=True)


class StepProfiler:
    """Wall time per part of the rollout loop (--profile_steps).

    Wraps the env's physics step, render, scene update and observation compute and the policy call. CUDA is
    synchronized before and after each part, so GPU work is charged to the part that issued it.
    """

    WARMUP_STEPS = 100

    def __init__(self, env, policy, steps: int):
        self.steps = steps
        self.count = 0
        self.active = False
        self.done = False
        self.parts: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self._wrap(env.sim, "step", "physics (sim.step)")
        self._wrap(env.sim, "render", "render (sim.render: cameras + GUI)")
        self._wrap(env.scene, "update", "scene.update")
        self._wrap(env.observation_manager, "compute", "observations (incl. camera read)")
        self._wrap(policy, "get_action", "policy.get_action")

    def _wrap(self, obj, name: str, label: str):
        fn = getattr(obj, name)
        self.parts[label] = 0.0
        self.calls[label] = 0

        def timed(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            self.parts[label] += time.perf_counter() - t0
            self.calls[label] += 1
            return out

        setattr(obj, name, timed)

    def begin_step(self):
        if self.count == self.WARMUP_STEPS:
            self.active = True
            torch.cuda.synchronize()
            self._t0 = time.perf_counter()

    def end_step(self, num_envs: int):
        self.count += 1
        if self.active and self.count == self.WARMUP_STEPS + self.steps:
            torch.cuda.synchronize()
            total = time.perf_counter() - self._t0
            self.active = False
            self.done = True
            print(f"[profile] {self.steps} steps x {num_envs} envs in {total:.1f} s: "
                  f"{self.steps / total:.1f} steps/s, {self.steps * num_envs / total:.1f} env-steps/s", flush=True)
            for label, sec in [*self.parts.items(), ("other (loop, logging, rate limiter)", total - sum(self.parts.values()))]:
                calls = self.calls.get(label, self.steps)
                print(f"[profile] {label:40s} {sec / self.steps * 1000:7.1f} ms/step {sec / total * 100:5.1f}%"
                      f"  ({calls} calls)", flush=True)


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


class Controller:
    def __init__(self):
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            self._on_keyboard_event,
        )
        self.reset_state = False

    def __del__(self):
        if (
            hasattr(self, "_input")
            and hasattr(self, "_keyboard")
            and hasattr(self, "_keyboard_sub")
        ):
            self._input.unsubscribe_from_keyboard_events(
                self._keyboard, self._keyboard_sub
            )
            self._keyboard_sub = None

    def reset(self):
        self.reset_state = False

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "R":
                self.reset_state = True
        return True


def _shape_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return type(value).__name__


def _print_mapping_shapes(title: str, values: dict[str, Any]) -> None:
    print(title)
    for key in sorted(values):
        print(f"  {key}: {_shape_summary(values[key])}")


class LeRobotSyncPolicy:
    """Local LeRobot inference path matching the async server pipeline."""

    def __init__(
        self,
        policy_type: str,
        pretrained_name_or_path: str,
        camera_infos: dict[str, tuple[int, int]],
        actions_per_chunk: int | None,
        device: str,
        debug_policy_shapes: bool = False,
        extra_state_names: list[str] | None = None,
    ):
        self.device = device
        self.debug_policy_shapes = debug_policy_shapes
        self.state_joint_names = FRANKA_JOINT_NAMES
        # Values appended to the joint positions in observation.state, read from observation_dict["extra_state"].
        self.extra_state_names = list(extra_state_names or [])
        self.action_dim = 8

        self.lerobot_features = self._build_lerobot_features(camera_infos)
        self.camera_keys = list(camera_infos.keys())

        print(
            f"Loading local LeRobot policy '{policy_type}' from {pretrained_name_or_path}...",
            flush=True,
        )
        # Strip training-only fields that newer LeRobot adds but the
        # inference-side LeRobot doesn't accept. Safe because these flags
        # never affect inference. See _patch_lerobot_config above.
        _patch_lerobot_config(pretrained_name_or_path)
        policy_class = get_policy_class(policy_type)
        self.policy = policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)
        self.policy.to(device)
        self.policy.eval()
        if actions_per_chunk is not None:
            self._override_n_action_steps(actions_per_chunk)
        print(f"[SyncPolicy] {self._config_horizon_summary()}", flush=True)

        device_override = {"device": device}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": {}},
            },
            postprocessor_overrides={"device_processor": device_override},
        )
        print("Local LeRobot policy is ready.", flush=True)

    def _override_n_action_steps(self, n_action_steps: int) -> None:
        """Replace n_action_steps of the loaded checkpoint, within the limits the policy supports."""
        config = self.policy.config
        if not hasattr(config, "n_action_steps"):
            raise ValueError(
                f"--policy_action_horizon is not supported by '{config.type}': its config has no n_action_steps."
            )
        if n_action_steps <= 0:
            raise ValueError(f"--policy_action_horizon must be positive, got {n_action_steps}.")
        if getattr(config, "temporal_ensemble_coeff", None) is not None and n_action_steps != 1:
            raise ValueError("--policy_action_horizon must be 1 for ACT with temporal ensembling.")
        if hasattr(config, "horizon") and hasattr(config, "n_obs_steps"):
            # Diffusion Policy keeps actions[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps] of the horizon.
            max_steps = config.horizon - config.n_obs_steps + 1
        else:
            max_steps = getattr(config, "chunk_size", None)
        if max_steps is not None and n_action_steps > max_steps:
            raise ValueError(
                f"--policy_action_horizon={n_action_steps} exceeds the {max_steps} actions that one inference of"
                f" this checkpoint predicts."
            )
        print(
            f"[SyncPolicy] n_action_steps: checkpoint {config.n_action_steps} -> override {n_action_steps}",
            flush=True,
        )
        config.n_action_steps = n_action_steps
        # The action queues are sized from n_action_steps, so rebuild them.
        self.reset()

    def reset(self):
        policy_reset = getattr(self.policy, "reset", None)
        if callable(policy_reset):
            policy_reset()

    def _build_lerobot_features(
        self, camera_infos: dict[str, tuple[int, int]]
    ) -> dict[str, dict]:
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names) + len(self.extra_state_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names] + self.extra_state_names,
            }
        }
        for camera_key, camera_image_shape in camera_infos.items():
            features[f"observation.images.{camera_key}"] = {
                "dtype": "image",
                "shape": (camera_image_shape[0], camera_image_shape[1], 3),
                "names": ["height", "width", "channels"],
            }
        return features

    def _build_raw_observation(
        self, cpu_observation: dict, env_index: int
    ) -> dict[str, Any]:
        """One env's raw observation from the batch already copied to the CPU (see ``get_action``)."""
        raw_observation = {
            key: cpu_observation[key][env_index].astype(np.uint8)
            for key in self.camera_keys
        }
        task = cpu_observation["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = cpu_observation["joint_pos"]

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()
        for i, name in enumerate(self.extra_state_names):
            raw_observation[name] = float(cpu_observation["extra_state"][env_index, i])

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call. GROOT's per-env
        language encoding can produce different token lengths, so tensor
        dimensions after the batch dimension are padded before concatenation.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                if any(value.shape[1:] != first.shape[1:] for value in values[1:]):
                    max_shape = tuple(max(value.shape[dim] for value in values) for dim in range(1, first.ndim))
                    pad_value = self._tensor_batch_pad_value(key)
                    padded = []
                    for value in values:
                        target = value.new_full((value.shape[0], *max_shape), pad_value)
                        # Eagle's tokenizer is configured for left padding;
                        # preserve that convention for token ids and masks.
                        left_pad = "input_ids" in key or "attention_mask" in key
                        starts = [0] * (value.ndim - 1)
                        if left_pad:
                            starts[-1] = max_shape[-1] - value.shape[-1]
                        slices = (slice(None),) + tuple(
                            slice(start, start + size) for start, size in zip(starts, value.shape[1:])
                        )
                        target[slices] = value
                        padded.append(target)
                    values = padded
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

    def _tensor_batch_pad_value(self, key: str) -> float | int:
        """Return the correct padding value for a variable-length processor tensor."""
        if "mask" in key:
            return 0
        if "input_ids" in key:
            # GROOT's processor owns the tokenizer used for Eagle inputs. Read
            # its pad id instead of assuming that the tokenizer uses zero.
            for step in getattr(self.preprocessor, "steps", []):
                processor = getattr(step, "_proc", None)
                tokenizer = getattr(processor, "tokenizer", None)
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    return pad_id
            return 0
        return 0

    def _config_horizon_summary(self) -> str:
        names = ["chunk_size", "n_action_steps", "action_chunk_size", "action_horizon"]
        values = []
        for name in names:
            if hasattr(self.policy.config, name):
                values.append(f"{name}={getattr(self.policy.config, name)}")
        return ", ".join(values) if values else "no known horizon fields found"

    def _prepare_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = raw_observation_to_observation(
            raw_observation,
            self.lerobot_features,
            self.policy.config.image_features,
        )
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Prepared observation:", observation)

        observation = self.preprocessor(observation)
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Preprocessed observation:", observation)
        return observation

    def _predict_lerobot_actions(self, observation: dict[str, Any]) -> torch.Tensor:
        # ACT refills its action queue (one inference) only when the queue is empty; with temporal
        # ensembling, or for policies without a queue, every step is treated as an inference.
        queue = getattr(self.policy, "_action_queue", None)
        ensembling = getattr(self.policy.config, "temporal_ensemble_coeff", None) is not None
        self.last_new_chunk = ensembling or queue is None or len(queue) == 0
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    @property
    def queued_actions(self) -> int | None:
        """Actions left in the policy's queue before its next inference; None without a queue (or with ensembling)."""
        queue = getattr(self.policy, "_action_queue", None)
        if queue is None or getattr(self.policy.config, "temporal_ensemble_coeff", None) is not None:
            return None
        return len(queue)

    def get_action(self, observation_dict: dict) -> torch.Tensor:
        if self.queued_actions:
            # ACT's select_action pops the next queued action without reading the observation, so skip building
            # it: the same action, without copying and preprocessing every camera image on every step.
            self.last_new_chunk = False
            with torch.inference_mode():
                action_tensor = self.postprocessor(self.policy.select_action({}))
            return torch.from_numpy(self._convert_actions_to_leisaac(action_tensor))

        num_envs = observation_dict["joint_pos"].shape[0]
        # Copy each GPU tensor to the CPU once for all envs, not once per env.
        cpu_observation = {
            key: observation_dict[key].cpu().numpy() for key in [*self.camera_keys, "joint_pos"]
        }
        cpu_observation["task_description"] = observation_dict["task_description"]
        if self.extra_state_names:
            cpu_observation["extra_state"] = observation_dict["extra_state"].cpu().numpy()
        obs_batch = []
        for env_index in range(num_envs):
            raw_observation = self._build_raw_observation(cpu_observation, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        observation = self._collate_observations(obs_batch)
        action_tensor = self._predict_lerobot_actions(observation)
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def preprocess_obs_dict(obs_dict: dict, language_instruction: str, extra_state: torch.Tensor | None = None):
    obs_dict["task_description"] = language_instruction
    if extra_state is not None:
        obs_dict["extra_state"] = extra_state
    return obs_dict


SORTING_TARGET_NAMES = [
    f"target.{block}.{b}" for block in ("bridge", "cylinder", "triangle") for b in ("bin_1", "bin_2", "bin_3")
]


def sorting_target_state(env) -> torch.Tensor:
    """``(num_envs, 9)`` one-hot of each block's target bin (``SORTING_TARGET_NAMES`` order), the
    ``scripts/advanced/add_sorting_target_state.py`` encoding."""
    target = env.sorting_target_bin  # (num_envs, 3 blocks), bin index
    return torch.nn.functional.one_hot(target, num_classes=3).float().flatten(1)


def _load_advanced(name: str):
    import importlib.util

    path = _Path(__file__).resolve().parent / "advanced" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Right after a reset the renderer blends the previous episode's colors into the first frames (2-18 policy steps in
# vdiag_seen_s42; a red bin turning green reads yellow), so the target is read over steps [READ_START, READ_END) of
# each round (exp log 12.22). Before READ_START the latest reading is used provisionally.
READ_START = 20
READ_END = 40
SORTING_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]  # bin of each block


class VisualSortingTarget:
    """``--visual_sorting_target``: each env's target bins (``sorting_target_state`` encoding) read from the front
    camera by ``scripts/advanced/visual_sorting_target.py``. Every policy step in [READ_START, READ_END) of a round
    votes for one of the 6 permutations block -> bin (a reading with a repeated bin color abstains); if none voted by
    READ_END, the voting goes on until the first valid reading (at most VOTE_MAX steps). The target is the most voted
    permutation and stays fixed after the window. Before the window the latest valid reading is used.

    v1 (until commit d8dda17, exp log 12.18-12.19) voted per block over steps 0-9 and fell back to the bin order on a
    repeated bin color, which sent two blocks to one bin."""

    VOTE_MAX = 80
    LOG_STEPS = READ_END  # per-step readings logged for diagnosis (exp log 12.19)
    IMAGE_STEPS = 12

    def __init__(self, model_path: str, env, camera_key: str = "front", debug_dir: str | None = None):
        module = _load_advanced("visual_sorting_target")
        self.model = module.VisualSortingModel(model_path)
        self.blocks, self.bins = module.BLOCKS, module.BINS
        self.camera_key = camera_key
        self.num_envs = env.num_envs
        self.device = env.device
        self.debug_dir = _Path(debug_dir) if debug_dir else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.first_episode = 0
        self.reset()

    def reset(self, first_episode: int = 0) -> None:
        """Call right after the reset that starts a round; ``first_episode`` is the episode index of env 0."""
        self.votes = np.zeros((self.num_envs, len(SORTING_PERMS)), dtype=np.int64)
        self.latest = [None] * self.num_envs  # latest valid reading (permutation index)
        self.step_log = [[] for _ in range(self.num_envs)]  # per step: block colors + bin colors (palette indices)
        self.steps = 0
        self.first_episode = first_episode

    def _voting(self, e: int) -> bool:
        return READ_START <= self.steps < READ_END or (READ_END <= self.steps < self.VOTE_MAX and self.votes[e].sum() == 0)

    def _choice(self, e: int) -> int:
        if self.votes[e].sum() > 0:
            return int(self.votes[e].argmax())
        return self.latest[e] if self.latest[e] is not None else 0

    def __call__(self, policy_obs: dict) -> torch.Tensor:
        if self.steps < max(self.VOTE_MAX, self.LOG_STEPS):
            need = [e for e in range(self.num_envs)
                    if self.steps < max(READ_END, self.LOG_STEPS) or self._voting(e)]
            images = policy_obs[self.camera_key].detach().to("cpu").numpy() if need else None
            for e in need:
                blocks, bins = self.model.detect(images[e])
                if self.steps < self.LOG_STEPS:
                    self.step_log[e].append([int(c) for c in blocks + bins])
                a = self.model.assignment_of(blocks, bins)
                if a is not None:
                    self.latest[e] = SORTING_PERMS.index(a)
                    if self._voting(e):
                        self.votes[e, self.latest[e]] += 1
                if self.debug_dir is not None and self.steps < self.IMAGE_STEPS:
                    from PIL import Image

                    img = images[e]
                    img = (img * 255 if img.max() <= 1.5 else img).clip(0, 255).astype(np.uint8)
                    Image.fromarray(img).save(self.debug_dir / f"{self.first_episode + e:04d}_s{self.steps:02d}.png")
        self.steps += 1
        target = torch.tensor([SORTING_PERMS[self._choice(e)] for e in range(self.num_envs)], device=self.device)
        return torch.nn.functional.one_hot(target, num_classes=len(self.bins)).float().flatten(1)

    def record(self, e: int, true_target: list[int] | None) -> dict:
        chosen = list(SORTING_PERMS[self._choice(e)])
        out = {
            "visual_target_bin": {b: self.bins[k] for b, k in zip(self.blocks, chosen)},
            "visual_perm_votes": self.votes[e].tolist(),
            "visual_steps": self.step_log[e],
        }
        if true_target is not None:
            out["visual_target_right"] = [int(c == t) for c, t in zip(chosen, true_target)]
        return out


class MatcherTarget:
    """``--matcher_target``: each env's target bins from the learned color matcher
    (``scripts/advanced/color_matcher.py``) on the front camera: the matcher's logits are averaged over the policy
    steps [READ_START, READ_END) of a round (before READ_START the latest step's logits are used), then fixed. The
    weights come from a ``color_matcher.py`` checkpoint (.pt) or from a policy checkpoint trained with
    ``train_act_match.py`` (``model.matcher.*``). ``soft``: the permutation-marginal assignment probabilities (as in
    train_act_match.py training); otherwise the one-hot of the best permutation (as act_cst_v1 was trained).
    ``per_block``: no one-block-per-bin constraint, each block's own softmax / argmax over the bins. The averaged
    logits are logged, so either reading can be scored afterwards."""

    def __init__(self, path: str, env, soft: bool, per_block: bool = False, camera_key: str = "front"):
        cm = _load_advanced("color_matcher")
        self.cm = cm
        p = _Path(path)
        if p.suffix == ".pt":
            state = torch.load(p, map_location="cpu")["state_dict"]
        else:
            from safetensors.torch import load_file

            full = load_file(str(p / "model.safetensors" if p.is_dir() else p))
            state = {k[len("model.matcher."):]: v for k, v in full.items() if k.startswith("model.matcher.")}
            if not state:
                raise ValueError(f"{path}: no model.matcher.* weights")
        self.model = cm.matcher_from_state(state)
        self.model.to(env.device).eval()
        per_block = per_block or isinstance(self.model, cm.BlockMatcher)  # it has no one-block-per-bin reading
        print(f"[rollout] matcher target from {path} ({'soft' if soft else 'hard'}{', per block' if per_block else ''})", flush=True)
        self.soft = soft
        self.per_block = per_block
        self.camera_key = camera_key
        self.num_envs = env.num_envs
        self.device = env.device
        self.blocks, self.bins = cm.BLOCKS, cm.BINS
        self.reset()

    def reset(self, first_episode: int = 0) -> None:
        self.sum = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self.n = 0
        self.latest = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self.step_log = [[] for _ in range(self.num_envs)]  # per step: permutation index, or [bin of each block]
        self.steps = 0

    def _logits(self) -> torch.Tensor:
        return self.sum / self.n if self.n > 0 else self.latest

    @torch.no_grad()
    def __call__(self, policy_obs: dict) -> torch.Tensor:
        if self.steps < READ_END:
            x = policy_obs[self.camera_key].to(self.device).float()
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            if x.max() > 1.5:
                x = x / 255
            logits = self.model(x)
            self.latest = logits
            best = logits.argmax(-1) if self.per_block else self.cm.ColorMatcher.perm_scores(logits).argmax(-1)
            for e, k in enumerate(best.tolist()):
                self.step_log[e].append(k)
            if self.steps >= READ_START:
                self.sum += logits
                self.n += 1
        self.steps += 1
        return self._target(self._logits())

    def _target(self, logits: torch.Tensor) -> torch.Tensor:
        if self.per_block:
            return self.cm.ColorMatcher.block_target(logits, soft=self.soft)
        return self.cm.ColorMatcher.soft_target(logits) if self.soft else self.cm.ColorMatcher.hard_target(logits)

    def record(self, e: int, true_target: list[int] | None) -> dict:
        lo = self._logits()[e : e + 1]
        if self.per_block:
            chosen = lo[0].argmax(-1).tolist()
            probs = self.cm.ColorMatcher.block_target(lo).view(3, 3)
        else:
            chosen = list(SORTING_PERMS[int(self.cm.ColorMatcher.perm_scores(lo).argmax(-1))])
            probs = self.cm.ColorMatcher.soft_target(lo).view(3, 3)
        out = {
            "matcher_target_bin": {b: self.bins[k] for b, k in zip(self.blocks, chosen)},
            "matcher_probs": [[round(v, 4) for v in row] for row in probs.tolist()],
            "matcher_logits": [[round(v, 3) for v in row] for row in lo[0].tolist()],
            "matcher_steps": self.step_log[e],
        }
        if true_target is not None:
            out["matcher_target_right"] = [int(c == t) for c, t in zip(chosen, true_target)]
        return out


def get_policy_type(policy_type_arg: str) -> str:
    if not policy_type_arg.startswith("lerobot-"):
        raise ValueError(
            f"rollout.py only supports local LeRobot policies, got '{policy_type_arg}'. "
            "Use --policy_type=lerobot-<type>."
        )
    return policy_type_arg.split("lerobot-", 1)[1]


def get_camera_infos(
    env: ManagerBasedRLEnv, policy_obs_dict: dict
) -> dict[str, tuple[int, int]]:
    camera_infos = {}
    for key, sensor in env.scene.sensors.items():
        if isinstance(sensor, Camera) and key in policy_obs_dict:
            camera_infos[key] = sensor.image_shape
    return camera_infos


def _repo_relative(path: str) -> str:
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


class EpisodeProgress:
    """Per-episode diagnostics written as the optional ``progress`` record of the rollout log.

    Tracked for each env until its first termination (IsaacLab auto-resets a terminated env inside
    ``env.step``, so the step that ends an episode already shows the reset scene and is not tracked):
    - which objects lie in their target container, with the success term's own ranges, at the last tracked step
      (all of them for a succeeded episode), and the step each one first entered it;
    - idle time: steps whose arm joint speed is below IDLE_JOINT_SPEED, as a fraction and as the longest run;
    - lift: for each object, its highest point minus its height at the start of the episode (m), which tells a
      missed grasp (never lifted) from a dropped one (lifted, then not in the container).
    Containers: Toy Blocks has one storage box (success term with storage_box_cfg and x/y/z_range params). Toy Blocks
    Color Sorting has three bins and a target bin per block (``env.sorting_target_bin``); there ``placed_in`` also
    tells which bin each block ended in (None: no bin), so a block in a bin of the wrong color shows, and
    ``block_colors`` / ``bin_colors`` are the color names of the episode, taken at the reset that started it. Other
    tasks get only the idle fields.
    """

    # rad/s, norm over the 7 arm joints. In the Toy Blocks demonstrations only 4.5% of frames are below it.
    IDLE_JOINT_SPEED = 0.02

    def __init__(self, env: ManagerBasedRLEnv, env_cfg):
        self.env = env
        self.num_envs = env.num_envs
        robot = env.scene["robot"]
        self.arm_ids = [robot.data.joint_names.index(name) for name in FRANKA_JOINT_NAMES if "finger" not in name]
        params = getattr(getattr(getattr(env_cfg, "terminations", None), "success", None), "params", None) or {}
        ranges = all(k in params for k in ("x_range", "y_range", "z_range"))
        self.box_params = None  # x/y/z ranges (and storage_box_cfg for Toy Blocks) when objects are tracked
        self.sorting = None  # Color Sorting: sorting module
        if "storage_box_cfg" in params and ranges:
            self.box_params = params
            self.object_names = [
                cfg.name for key, cfg in params.items() if key.endswith("_cfg") and key != "storage_box_cfg"
            ]
        elif hasattr(env, "sorting_target_bin") and ranges:
            from simulator.tasks.toy_blocks_color_sorting import sorting

            self.box_params = params
            self.sorting = sorting
            self.object_names = list(sorting.BLOCK_NAMES)
        self.reset()

    def reset(self) -> None:
        """Call right after the reset that starts a round."""
        device = self.env.device
        self.steps = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.idle_steps = torch.zeros_like(self.steps)
        self.idle_run = torch.zeros_like(self.steps)
        self.max_idle_run = torch.zeros_like(self.steps)
        if self.box_params is not None:
            n = len(self.object_names)
            self.in_box = torch.zeros(self.num_envs, n, dtype=torch.bool, device=device)
            self.first_in_box = torch.full((self.num_envs, n), -1, dtype=torch.long, device=device)
            self.start_z = self._object_heights()
            self.max_z = self.start_z.clone()
        if self.sorting is not None:
            # A terminated env is reset (and recolored) inside env.step: keep this round's assignment.
            self.target = self.env.sorting_target_bin.clone()
            self.placed = torch.full((self.num_envs, len(self.object_names)), -1, dtype=torch.long, device=device)
            self.block_colors = [dict(c) for c in self.env.sorting_block_colors]
            self.bin_colors = [dict(c) for c in self.env.sorting_bin_colors]

    def _object_heights(self) -> torch.Tensor:
        return torch.stack([self.env.scene[name].data.root_pos_w[:, 2] for name in self.object_names], dim=1)

    def _objects_in_box(self) -> torch.Tensor:
        from isaaclab.utils.math import quat_apply_inverse

        p = self.box_params
        box = self.env.scene[p["storage_box_cfg"].name]
        inside = []
        for name in self.object_names:
            offset = quat_apply_inverse(box.data.root_quat_w, self.env.scene[name].data.root_pos_w - box.data.root_pos_w)
            ok = torch.ones(self.num_envs, dtype=torch.bool, device=self.env.device)
            for axis, (low, high) in enumerate((p["x_range"], p["y_range"], p["z_range"])):
                ok = ok & (offset[:, axis] > low) & (offset[:, axis] < high)
            inside.append(ok)
        return torch.stack(inside, dim=1)

    def update(self, tracked: torch.Tensor) -> None:
        """Call after ``env.step`` with the envs whose episode is still running after this step."""
        self.steps = self.steps + tracked.long()
        speed = torch.linalg.norm(self.env.scene["robot"].data.joint_vel[:, self.arm_ids], dim=1)
        idle = (speed < self.IDLE_JOINT_SPEED) & tracked
        self.idle_steps = self.idle_steps + idle.long()
        self.idle_run = torch.where(idle, self.idle_run + 1, torch.where(tracked, 0, self.idle_run))
        self.max_idle_run = torch.maximum(self.max_idle_run, self.idle_run)
        if self.box_params is not None:
            if self.sorting is not None:
                p = self.box_params
                placed = self.sorting.block_bins(self.env, p["x_range"], p["y_range"], p["z_range"])
                self.placed = torch.where(tracked[:, None], placed, self.placed)
                now = placed == self.target
            else:
                now = self._objects_in_box()
            self.in_box = torch.where(tracked[:, None], now, self.in_box)
            entered = now & tracked[:, None] & (self.first_in_box < 0)
            self.first_in_box = torch.where(entered, self.steps[:, None], self.first_in_box)
            self.max_z = torch.where(tracked[:, None], torch.maximum(self.max_z, self._object_heights()), self.max_z)

    def record(self, e: int, succeeded: bool) -> dict:
        dt = self.env.step_dt
        steps = int(self.steps[e])
        out = {
            "tracked_steps": steps,
            "idle_fraction": round(int(self.idle_steps[e]) / max(steps, 1), 4),
            "max_idle_s": round(int(self.max_idle_run[e]) * dt, 3),
        }
        if self.box_params is not None:
            in_box = [True] * len(self.object_names) if succeeded else self.in_box[e].tolist()
            out["objects_in_box"] = dict(zip(self.object_names, in_box))
            out["num_in_box"] = int(sum(in_box))
            # In a succeeded episode the last object enters the box on the final (untracked) step.
            first = [s if s >= 0 else (steps + 1 if succeeded else -1) for s in self.first_in_box[e].tolist()]
            out["first_in_box_s"] = {
                name: (round(s * dt, 3) if s >= 0 else None) for name, s in zip(self.object_names, first)
            }
            lift = (self.max_z[e] - self.start_z[e]).tolist()
            out["lift_m"] = {name: round(v, 3) for name, v in zip(self.object_names, lift)}
        if self.sorting is not None:
            bins = self.sorting.BIN_NAMES
            # A succeeded episode's last block enters its bin on the final (untracked) step.
            placed = self.target[e].tolist() if succeeded else self.placed[e].tolist()
            out["placed_in"] = {name: (bins[k] if k >= 0 else None) for name, k in zip(self.object_names, placed)}
            out["target_bin"] = {name: bins[k] for name, k in zip(self.object_names, self.target[e].tolist())}
            out["block_colors"] = self.block_colors[e]
            out["bin_colors"] = self.bin_colors[e]
        return out


class StepTrace:
    """Optional per-step trace (--trace_dir), one compressed ``round_<n>.npz`` per round plus ``meta.json``.

    Every per-step array is taken before ``env.step``: the state the policy acted on and the action it chose.
    - t (steps), active (env still in its first episode of the round), new_chunk (the policy ran an inference),
      action (num_envs, 8), joint_pos, ee_pos (panda_hand, env frame), finger_width (sum of both fingers),
      obj_pos / obj_quat (env frame, objects in meta.json order);
    - image_t and images_<camera> (uint8, downsampled by IMAGE_DOWNSAMPLE) every --trace_image_every steps;
    - per round: episode (index in the rollout log), succeeded, box_pos / box_quat (env frame).
    """

    IMAGE_DOWNSAMPLE = 4

    def __init__(self, env: ManagerBasedRLEnv, env_cfg, out_dir: str, image_every: int, camera_keys: list[str]):
        self.env = env
        self.out_dir = out_dir
        self.image_every = image_every
        self.camera_keys = camera_keys
        os.makedirs(out_dir, exist_ok=True)
        robot = env.scene["robot"]
        self.ee_idx = list(robot.data.body_names).index("panda_hand")
        self.finger_ids = [list(robot.data.joint_names).index(j) for j in ("panda_finger_joint1", "panda_finger_joint2")]
        params = getattr(getattr(getattr(env_cfg, "terminations", None), "success", None), "params", None) or {}
        self.box_name = params["storage_box_cfg"].name if "storage_box_cfg" in params else None
        self.object_names = [
            cfg.name for key, cfg in params.items() if key.endswith("_cfg") and key != "storage_box_cfg"
        ] or list(getattr(env_cfg, "tracked_object_names", []))
        meta = {
            "step_dt": env.step_dt,
            "joint_names": list(robot.data.joint_names),
            "object_names": self.object_names,
            "box_name": self.box_name,
            "box_ranges": {k: list(params[k]) for k in ("x_range", "y_range", "z_range") if k in params},
            "camera_keys": camera_keys,
            "image_every": image_every,
            "image_downsample": self.IMAGE_DOWNSAMPLE,
            "checkpoint": args_cli.policy_checkpoint_path,
            "policy_action_horizon": args_cli.policy_action_horizon,
            "seed": args_cli.seed,
            "num_envs": env.num_envs,
        }
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            _json.dump(meta, f, indent=1)
        print(f"[rollout] per-step trace: {out_dir}", flush=True)
        self.round = None

    def start_round(self, round_index: int, first_episode: int, batch: int) -> None:
        self.round = round_index
        self.first_episode = first_episode
        self.batch = batch
        self.t = 0
        self.rows = {k: [] for k in ("active", "new_chunk", "action", "joint_pos", "ee_pos", "finger_width", "obj_pos", "obj_quat")}
        self.image_t = []
        self.images = {k: [] for k in self.camera_keys}

    def record(self, active: torch.Tensor, new_chunk: bool, actions: torch.Tensor, policy_obs: dict) -> None:
        scene = self.env.scene
        origins = scene.env_origins
        robot = scene["robot"].data
        cpu = lambda x: x.detach().to("cpu").numpy()  # noqa: E731
        self.rows["active"].append(cpu(active))
        self.rows["new_chunk"].append(bool(new_chunk))
        self.rows["action"].append(cpu(actions).astype(np.float32))
        self.rows["joint_pos"].append(cpu(robot.joint_pos).astype(np.float32))
        self.rows["ee_pos"].append(cpu(robot.body_pos_w[:, self.ee_idx] - origins).astype(np.float32))
        self.rows["finger_width"].append(cpu(robot.joint_pos[:, self.finger_ids].sum(dim=-1)).astype(np.float32))
        if self.object_names:
            self.rows["obj_pos"].append(
                np.stack([cpu(scene[n].data.root_pos_w - origins) for n in self.object_names], axis=1).astype(np.float32)
            )
            self.rows["obj_quat"].append(
                np.stack([cpu(scene[n].data.root_quat_w) for n in self.object_names], axis=1).astype(np.float32)
            )
        if self.image_every > 0 and self.t % self.image_every == 0:
            d = self.IMAGE_DOWNSAMPLE
            self.image_t.append(self.t)
            for k in self.camera_keys:
                self.images[k].append(cpu(policy_obs[k][:, ::d, ::d]).astype(np.uint8))
        self.t += 1

    def end_round(self, success_mask: torch.Tensor) -> None:
        scene = self.env.scene
        out = {k: np.asarray(v) for k, v in self.rows.items() if len(v)}
        out["t"] = np.arange(self.t)
        out["episode"] = np.arange(self.first_episode, self.first_episode + self.env.num_envs)
        out["valid"] = np.arange(self.env.num_envs) < self.batch
        out["succeeded"] = success_mask.detach().to("cpu").numpy()
        if self.box_name is not None:
            box = scene[self.box_name].data
            out["box_pos"] = (box.root_pos_w - scene.env_origins).detach().to("cpu").numpy()
            out["box_quat"] = box.root_quat_w.detach().to("cpu").numpy()
        if self.image_t:
            out["image_t"] = np.asarray(self.image_t)
            for k, v in self.images.items():
                out[f"images_{k}"] = np.asarray(v)
        path = os.path.join(self.out_dir, f"round_{self.round:03d}.npz")
        np.savez_compressed(path, **out)
        print(f"[rollout] trace written: {path}", flush=True)


class EpisodeVideo:
    """Optional per-episode videos (--video_dir) of the policy's camera images, for watching the policy.

    Each frame is the camera images of one env side by side (camera_keys order) with the episode time; an env stops
    recording at its first termination, and its file is renamed with the outcome when the round ends.
    """

    HOLD_S = 1.0  # last frame repeated with the outcome, so the result is visible at the end of the clip

    def __init__(self, out_dir: str, every: int, camera_keys: list[str], step_dt: float, label: str):
        import cv2
        import imageio

        self.cv2, self.imageio = cv2, imageio
        self.out_dir = out_dir
        self.every = max(1, every)
        self.camera_keys = camera_keys
        self.step_dt = step_dt
        self.fps = round(1.0 / (step_dt * self.every))
        self.label = label
        os.makedirs(out_dir, exist_ok=True)
        print(f"[rollout] episode videos: {out_dir} ({self.fps} fps)", flush=True)
        self.writers = {}

    def start_round(self, first_episode: int, batch: int) -> None:
        self.first_episode = first_episode
        self.t = 0
        self.last = {}
        self.writers = {
            e: self.imageio.get_writer(
                os.path.join(self.out_dir, f"ep{first_episode + e:03d}.mp4"),
                fps=self.fps, codec="libx264", quality=7, macro_block_size=16,
            )
            for e in range(batch)
        }

    def _images(self, policy_obs: dict, e: int) -> np.ndarray:
        imgs = [policy_obs[k][e].detach().to("cpu").numpy().astype(np.uint8) for k in self.camera_keys]
        return np.concatenate(imgs, axis=1)

    def _annotate(self, images: np.ndarray, text: str, color) -> np.ndarray:
        frame = np.ascontiguousarray(images.copy())
        for (x, y), s in (((10, 28), text), ((10, frame.shape[0] - 12), self.label)):
            self.cv2.putText(frame, s, (x, y), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, self.cv2.LINE_AA)
            self.cv2.putText(frame, s, (x, y), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, self.cv2.LINE_AA)
        return frame

    def record(self, active: torch.Tensor, policy_obs: dict) -> None:
        if self.t % self.every == 0:
            for e, writer in self.writers.items():
                if bool(active[e]):
                    text = f"episode {self.first_episode + e}   t = {self.t * self.step_dt:5.1f} s"
                    images = self._images(policy_obs, e)
                    self.last[e] = (images, text)
                    writer.append_data(self._annotate(images, text, (255, 255, 255)))
        self.t += 1

    def end_round(self, success_mask: torch.Tensor) -> None:
        # Hold each env's last recorded frame (taken before it terminated; env.step resets a finished env at once)
        # with the outcome, then rename the file with it.
        for e, writer in self.writers.items():
            ok = bool(success_mask[e])
            if e in self.last:
                images, text = self.last[e]
                held = self._annotate(images, f"{text}   {'SUCCESS' if ok else 'TIME OUT'}",
                                      (80, 220, 80) if ok else (240, 80, 80))
                for _ in range(int(self.HOLD_S * self.fps)):
                    writer.append_data(held)
            writer.close()
            src = os.path.join(self.out_dir, f"ep{self.first_episode + e:03d}.mp4")
            os.replace(src, src[:-4] + ("_success" if ok else "_timeout") + ".mp4")
        self.writers = {}


def open_rollout_log(env_cfg, task_id: str, env) -> RolloutLogWriter:
    """Start the per-episode log outputs/rollout/<timestamp>.jsonl, read by `store.py compare --rollout-log`.

    Call after the first reset: the header records the robot base and fixed object poses, which never change.
    It also records the eval file path and its SHA-256, so a log can be traced back to the exact eval settings.
    """
    eval_file = _repo_relative(inspect.getsourcefile(type(env_cfg)))
    eval_sha = file_sha256(eval_file)
    path = os.path.join("outputs", "rollout", f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    header = {
        "eval_file": eval_file,
        "eval_sha256": eval_sha,
        "task": task_id,
        "seed": args_cli.seed,
        "checkpoint": args_cli.policy_checkpoint_path,
        "num_envs": args_cli.num_envs,
        "episode_length_s": env_cfg.episode_length_s,
        "num_rerenders_on_reset": env_cfg.num_rerenders_on_reset,
        "render_on_demand": args_cli.render_on_demand,
        "state_sorting_target": bool(args_cli.state_sorting_target),
        "visual_sorting_target": args_cli.visual_sorting_target,
        "matcher_target": args_cli.matcher_target,
        "matcher_soft": args_cli.matcher_soft,
        "matcher_per_block": args_cli.matcher_per_block,
        "robot_base": asset_pose(env.scene, "robot"),
        "fixed_objects": {name: asset_pose(env.scene, name) for name in getattr(env_cfg, "fixed_object_names", [])},
    }
    writer = RolloutLogWriter(path, header)
    print(f"[rollout] per-episode log: {writer.path}", flush=True)

    return writer


def reset_rollout_round(env, episode_start: int):
    """Reset a round with factors keyed by counted episode id.

    IsaacLab may auto-reset an env that finishes early.  The reset events use
    this context to restore that env's current factors during an auto-reset,
    so policy completion time cannot consume later counted episodes.  The
    episode ids are global, so ``num_envs`` only interleaves one fixed episode
    sequence across environment slots.
    """
    env._rollout_episode_ids = [episode_start + env_id for env_id in range(env.num_envs)]
    env._rollout_explicit_reset = True
    try:
        return env.reset()
    finally:
        env._rollout_explicit_reset = False


def main():
    task_id = resolve_task(args_cli.task)
    args_cli.task = task_id
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    robot_name = getattr(env_cfg, "robot_name", None)
    if robot_name != "franka_panda":
        raise ValueError(f"rollout.py supports Franka Panda tasks only, got robot_name={robot_name!r}.")
    # Same action space and robot settings as data collection.
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    print(f"[rollout] seed = {env_cfg.seed}", flush=True)
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    print(f"[rollout] episode_length_s = {env_cfg.episode_length_s}", flush=True)

    if args_cli.eval_rounds <= 0:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
    max_episode_count = args_cli.eval_rounds
    env_cfg.recorders = None
    if args_cli.rerender_on_reset is not None:
        env_cfg.num_rerenders_on_reset = args_cli.rerender_on_reset
    print(f"[rollout] num_rerenders_on_reset = {env_cfg.num_rerenders_on_reset}", flush=True)

    env: ManagerBasedRLEnv = gym.make(task_id, cfg=env_cfg).unwrapped

    # Warm up the renderer before the first reset. Headless Isaac Sim with
    # camera observations otherwise hangs the first env.reset() while the
    # Vulkan / DLSS / shader pipeline compiles — the worker sees no output
    # for several minutes and the eval looks dead. A handful of app updates
    # forces shader compilation and material warm-up to happen here, where
    # we can attribute it.
    print("[rollout] warming up renderer (20 app updates)...", flush=True)
    for _ in range(20):
        simulation_app.update()
    print("[rollout] resetting environment...", flush=True)
    # Every env interaction -- reset included -- must run under inference_mode.
    # IsaacLab's asset data buffers (e.g. RigidObjectData.root_link_pose_w) are
    # lazily refilled from PhysX on first access after a sim step, so whichever
    # mode the *step* runs in decides whether those cached tensors are inference
    # tensors. A reset outside inference_mode then does an in-place write
    # (`self._data.root_link_pose_w[env_ids] = ...`) on an inference tensor and
    # raises "Inplace update to inference tensor outside InferenceMode".
    with torch.inference_mode():
        obs_dict, _ = reset_rollout_round(env, 0)
        rollout_log = open_rollout_log(env_cfg, task_id, env)
    print("[rollout] env.reset() returned", flush=True)

    def instructions():
        """The task text per env after a reset: --policy_language_instruction for all, or each env's own text."""
        if args_cli.policy_language_instruction is not None:
            return args_cli.policy_language_instruction
        if hasattr(env_cfg, "task_text"):
            return [env_cfg.task_text(env, e) for e in range(env.num_envs)]
        return getattr(env_cfg, "task_description", None)

    language_instruction = instructions()
    if sum(map(bool, (args_cli.visual_sorting_target, args_cli.state_sorting_target, args_cli.matcher_target))) > 1:
        raise ValueError("--visual_sorting_target, --state_sorting_target and --matcher_target are exclusive")
    if args_cli.visual_sorting_target:
        visual_target = VisualSortingTarget(args_cli.visual_sorting_target, env, debug_dir=args_cli.visual_debug_dir)
    elif args_cli.matcher_target:
        visual_target = MatcherTarget(args_cli.matcher_target, env, soft=args_cli.matcher_soft, per_block=args_cli.matcher_per_block)
    else:
        visual_target = None

    def extra_state(policy_obs: dict):
        if visual_target is not None:
            return visual_target(policy_obs)
        return sorting_target_state(env) if args_cli.state_sorting_target else None

    policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction, extra_state(obs_dict["policy"]))
    camera_infos = get_camera_infos(env, policy_obs_dict)
    print(
        f"[rollout] camera_infos = {camera_infos}; loading policy...",
        flush=True,
    )

    policy = LeRobotSyncPolicy(
        policy_type=get_policy_type(args_cli.policy_type),
        pretrained_name_or_path=args_cli.policy_checkpoint_path,
        camera_infos=camera_infos,
        actions_per_chunk=args_cli.policy_action_horizon,
        device=args_cli.device,
        debug_policy_shapes=args_cli.debug_policy_shapes,
        extra_state_names=(
            SORTING_TARGET_NAMES
            if args_cli.state_sorting_target or args_cli.visual_sorting_target or args_cli.matcher_target
            else None
        ),
    )

    progress = EpisodeProgress(env, env_cfg)
    trace = (
        StepTrace(env, env_cfg, args_cli.trace_dir, args_cli.trace_image_every, policy.camera_keys)
        if args_cli.trace_dir
        else None
    )
    video = (
        EpisodeVideo(
            args_cli.video_dir, args_cli.video_every, policy.camera_keys, env.step_dt,
            f"{os.path.basename(os.path.dirname(os.path.normpath(args_cli.policy_checkpoint_path)))}  seed {args_cli.seed}",
        )
        if args_cli.video_dir
        else None
    )

    rate_limiter = RateLimiter(args_cli.step_hz) if args_cli.step_hz > 0 else None
    render_on_demand = args_cli.render_on_demand
    if render_on_demand > 0:
        if policy.queued_actions is None:
            raise ValueError("--render_on_demand needs a policy with an action queue (not temporal ensembling).")
        if rate_limiter is not None:
            raise ValueError("--render_on_demand needs --step_hz 0: the rate limiter renders while it waits.")
        if args_cli.trace_dir and args_cli.trace_image_every > 0:
            raise ValueError("--render_on_demand cannot be combined with trace images (--trace_image_every).")
    NO_RENDER_INTERVAL = 10**9  # env.step renders when its step counter is a multiple of render_interval
    check_cameras = {key: sensor for key, sensor in env.scene.sensors.items() if isinstance(sensor, Camera)}
    if render_on_demand > 0:
        # A camera with update_period > step_dt reads the renderer only every few steps and keeps that image in
        # between, so the inference image can come from up to that many steps back: all of them must be rendered.
        min_steps = max(
            [1] + [math.ceil(cam.cfg.update_period / env.step_dt - 1e-6) for cam in check_cameras.values()]
        )
        if render_on_demand < min_steps:
            raise ValueError(
                f"--render_on_demand {render_on_demand} is below {min_steps}, the camera update period in env steps:"
                " the inference image could be read in a step that was not rendered."
            )
    render_checks_left = args_cli.render_check
    profiler = StepProfiler(env, policy, args_cli.profile_steps) if args_cli.profile_steps > 0 else None
    controller = Controller()
    controller.reset()

    setup_dual_viewports()


    # Parallel evaluation runs `num_envs` episodes per synchronized round. All
    # envs reset together, step in lockstep on a batched policy call, and the
    # policy is reset at each round boundary so its internal queues never mix
    # state across episodes. IsaacLab may auto-reset an env once it terminates;
    # reset events restore its current round factors, and we latch each env's
    # FIRST outcome (success vs. time out) via `done_mask`.
    num_envs = env.num_envs
    success_count, episodes_done = 0, 0
    # The first round starts from the reset above, which already produced obs_dict.
    needs_reset = False
    while simulation_app.is_running():
        if max_episode_count > 0 and episodes_done >= max_episode_count:
            break
        if profiler is not None and profiler.done:
            break
        # Last round may need fewer than num_envs episodes; only count those.
        batch = (
            num_envs
            if max_episode_count <= 0
            else min(num_envs, max_episode_count - episodes_done)
        )
        print(
            f"[Evaluation] Evaluating episodes {episodes_done + 1}-{episodes_done + batch} "
            f"across {num_envs} parallel env(s)..."
        )

        if needs_reset:
            with torch.inference_mode():
                obs_dict, _ = reset_rollout_round(env, episodes_done)
        needs_reset = True
        # Initial positions, lighting, and instructions of this round's episodes, right after reset.
        with torch.inference_mode():
            round_factors = start_factors(env.scene, env_cfg, range(batch))
        language_instruction = instructions()
        for offset, factors in enumerate(round_factors):
            episode_index = episodes_done + offset
            instruction = (
                language_instruction[offset]
                if isinstance(language_instruction, (list, tuple))
                else language_instruction
            )
        policy.reset()
        controller.reset()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        success_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        # A final partial round still has a full simulator batch, but only the
        # first ``batch`` envs are counted.  Mark the remainder inactive so a
        # slow/failed extra env cannot keep the round alive or affect results.
        done_mask[batch:] = True
        progress.reset()
        if visual_target is not None:
            visual_target.reset(episodes_done)
        round_start_check = args_cli.render_check_round_start
        if trace is not None:
            trace.start_round(episodes_done // num_envs, episodes_done, batch)
        if video is not None:
            video.start_round(episodes_done, batch)

        while simulation_app.is_running():
            with torch.inference_mode():
                if controller.reset_state:
                    controller.reset()
                    break

                if profiler is not None:
                    profiler.begin_step()
                # With --render_on_demand, also check halfway through a chunk, where the cameras still hold a frame
                # from steps ago: a large change after the first extra render shows that the check sees new frames.
                if render_checks_left > 0 and (
                    policy.queued_actions == 0
                    or (render_on_demand > 0 and policy.queued_actions == policy.policy.config.n_action_steps // 2)
                ):
                    render_check(env, int(env.episode_length_buf[0].item()), check_cameras)
                    render_checks_left -= 1
                elif round_start_check:
                    print(f"[render_check] round {episodes_done // num_envs} start:", flush=True)
                    render_check(env, int(env.episode_length_buf[0].item()), check_cameras)
                round_start_check = False
                policy_obs_dict = preprocess_obs_dict(
                    obs_dict["policy"], language_instruction, extra_state(obs_dict["policy"])
                )
                actions = policy.get_action(policy_obs_dict).to(env.device)
                if render_on_demand > 0:
                    # The next inference reads the observation of the env.step that leaves the queue empty: render
                    # that step and the render_on_demand - 1 steps before it.
                    env.cfg.sim.render_interval = 1 if policy.queued_actions < render_on_demand else NO_RENDER_INTERVAL
                if trace is not None:
                    trace.record(~done_mask, policy.last_new_chunk, actions, policy_obs_dict)
                if video is not None:
                    video.record(~done_mask, policy_obs_dict)
                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)

                newly_done = (reset_terminated | reset_time_outs) & ~done_mask
                # A success DoneTerm reports via `terminated`; time out via `truncated`.
                success_mask |= reset_terminated & newly_done
                done_mask |= reset_terminated | reset_time_outs
                # Envs that terminated this step were already reset by env.step, so only the running ones count.
                progress.update(~done_mask)
                if bool(done_mask.all()):
                    break
                if rate_limiter:
                    rate_limiter.sleep(env)
                if profiler is not None:
                    profiler.end_step(num_envs)
                    if profiler.done:
                        break

        if render_on_demand > 0:
            # Every-step rendering leaves the round's last frame in the cameras, and the next round's first
            # observation reads it (the task does not re-render on reset): leave the same frame here.
            with torch.inference_mode():
                env.sim.render()
        for e in range(batch):
            status = "succeeded" if success_mask[e] else "failed" if done_mask[e] else "aborted"
            instruction = language_instruction[e] if isinstance(language_instruction, list) else language_instruction
            record = progress.record(e, bool(success_mask[e]))
            if visual_target is not None:
                true_target = progress.target[e].tolist() if progress.sorting is not None else None
                record = {**record, **visual_target.record(e, true_target)}
            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction, record)
        rollout_log.flush()
        if trace is not None:
            trace.end_round(success_mask)
        if video is not None:
            video.end_round(success_mask)

        round_success = int(success_mask[:batch].sum().item())
        success_count += round_success
        episodes_done += batch
        print(
            f"[Evaluation] round done: {round_success}/{batch} succeeded; "
            f"cumulative success rate: {success_count / episodes_done:.3f} "
            f"[{success_count}/{episodes_done}]"
        )

    if max_episode_count > 0:
        print(
            f"[Evaluation] Final success rate: {success_count / max_episode_count:.3f} "
            f" [{success_count}/{max_episode_count}]"
        )

    rollout_log.close()
    print(
        f"[rollout] per-episode log written to {rollout_log.path}; compare it with your dataset's store:"
        f" uv run python scripts/store.py compare --store stores/<repo_name> --spec <your spec>.ttl --rollout-log {rollout_log.path}",
        flush=True,
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
