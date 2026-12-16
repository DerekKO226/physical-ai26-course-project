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
    "--step_hz", type=int, default=60, help="Environment stepping rate in Hz."
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Seed of the environment. Drives object-position and lighting randomization; keep fixed to replicate results.",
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
    help="Path to the local LeRobot checkpoint (required for policy inference).",
)
parser.add_argument(
    "--debug_policy_shapes",
    action="store_true",
    help="Print observation and action tensor shapes around each local LeRobot inference call.",
)
parser.add_argument(
    "--replay_dataset",
    help="Local Toy Blocks dataset to use for fixed initial conditions.",
)
parser.add_argument(
    "--replay_expert_actions",
    action="store_true",
    help="Execute recorded actions instead of running policy inference during dataset replay.",
)
parser.add_argument(
    "--replay_episode",
    type=int,
    default=None,
    help="Zero-based demonstration index for --replay_dataset.",
)
parser.add_argument("--blue_ready_head", help="Classifier weights for the blue Approach stopping gate.")
parser.add_argument("--blue_ready_threshold", type=float, default=0.8,
                    help="Blue ready-to-descend score threshold.")
parser.add_argument("--mixed_place_checkpoints", nargs=4, metavar=("BLUE", "RED", "GREEN", "PLACE"),
                    help="Place all three blocks using learned XY gates and a shared Place policy.")
parser.add_argument("--phase_block", choices=("green_block", "red_block"), default="green_block",
                    help="Target block for scripted grasp and scripted release evaluation.")
parser.add_argument(
    "--phase_checkpoints", nargs="+", metavar="CHECKPOINT",
    help="Stage checkpoint paths in order: Approach, Grasp, then Place when used.",
)
parser.add_argument(
    "--phase_scripted_grasp", action="store_true",
    help="Use one Approach checkpoint, then descend, close and lift when measured XY error drops below 2 cm.",
)
parser.add_argument(
    "--phase_scripted_release", action="store_true",
    help="With scripted grasp, run a Place checkpoint and open over the box.",
)
parser.add_argument("--phase_stop_after_grasp", action="store_true",
                    help="Run only Approach and Grasp, then stop at a stable lift.")
parser.add_argument("--phase_test", choices=("approach", "grasp", "place"))
parser.add_argument("--phase_start_step", type=int, default=0, help="Expert prefix length for an isolated phase test.")
parser.add_argument("--failure_rollout_log", help="Replay a manually failed Toy Blocks start for expert recording.")
parser.add_argument("--failure_episode", type=int, help="One-based episode number from the evaluation terminal.")
parser.add_argument("--replay_frame", type=int, default=0, help="Recorded frame used to initialize the scene.")
parser.add_argument(
    "--intervention_from_reset", action="store_true",
    help="Wait at the reconstructed pose for B before starting human control.",
)
parser.add_argument(
    "--intervention_after_grasp", action="store_true",
    help="Run scripted grasp to a stable lift, then wait for B to start a Place demonstration.",
)
parser.add_argument("--intervention_repo_id", help="Record keyboard corrections to this local LeRobot dataset.")
parser.add_argument("--intervention_demos", type=int, default=5, help="Total saved corrections before stopping.")
parser.add_argument(
    "--intervention_frame", choices=("ee", "base", "front", "wrist"), default="ee",
    help="Keyboard motion axes: end-effector, robot base, front camera, or wrist camera.",
)
parser.add_argument(
    "--intervention_invert_motion", action="store_true",
    help="Invert the six keyboard translation directions during intervention.",
)
parser.add_argument("--intervention_resume", action="store_true", help="Append to the intervention dataset.")
parser.add_argument("--blue_flat_only", action="store_true", help="Record only resting, sideways blue cylinders.")
parser.add_argument("--place_replay_datasets", nargs=3, metavar=("BLUE", "RED", "GREEN"),
                    help="Record a balanced manual Place batch from three Approach datasets.")
parser.add_argument("--manual_grasp", action="store_true",
                    help="Let the operator grasp before recording Place from the final Approach frame.")
parser.add_argument("--place_from_approach", action="store_true",
                    help="Replay the final Approach frame, grasp automatically, then record Place.")
parser.add_argument("--held_place", action="store_true",
                    help="Sample a mixed-color Place start with a physically held block.")
parser.add_argument("--approach_varied", action="store_true",
                    help="Vary the target pose, basket contents, and starting arm posture.")
parser.add_argument("--red_approach_varied", action="store_true",
                    help="Vary the red block pose, basket contents, and starting arm posture.")
parser.add_argument("--approach_block", choices=("red_block", "blue_block", "green_block"), help="Target for manual recording.")
parser.add_argument("--approach_pose_deg", type=float, nargs=3, metavar=("ROLL", "PITCH", "YAW"),
                    help="Fixed rotation offsets from the default block pose, in degrees.")
parser.add_argument("--approach_spawn_z", type=float, default=0.0, help="Spawn height offset in metres.")
parser.add_argument("--intervention_goal", choices=("green-xy", "green-align", "green-lift", "green-above-box", "green-in-box", "green-over-box-release", "manual-place", "all-in-box"), default="green-lift")
parser.add_argument(
    "--diagnostic_every",
    type=int,
    default=0,
    help="Save annotated front/wrist PNGs every N simulation steps (0 disables; one environment).",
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


AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.place_replay_datasets:
    if args_cli.replay_dataset is not None or args_cli.approach_block or args_cli.held_place:
        parser.error("--place_replay_datasets selects the replay dataset and target automatically")
    if not args_cli.manual_grasp or not args_cli.place_from_approach or args_cli.intervention_demos % 3:
        parser.error("Mixed Approach replay requires --place_from_approach --manual_grasp and a demo count divisible by three")
    args_cli.replay_dataset = args_cli.place_replay_datasets[0]
    args_cli.replay_episode = 0 if args_cli.replay_episode is None else args_cli.replay_episode
    args_cli.approach_block = "blue_block"
if args_cli.diagnostic_every < 0:
    parser.error("--diagnostic_every must be non-negative")
if args_cli.diagnostic_every and (args_cli.num_envs != 1 or args_cli.policy_type != "lerobot-diffusion"):
    parser.error("--diagnostic_every requires lerobot-diffusion and --num_envs 1")

if (args_cli.replay_dataset is None) != (args_cli.replay_episode is None):
    parser.error("--replay_dataset and --replay_episode must be supplied together")
if args_cli.replay_frame < 0 or (args_cli.replay_frame and not args_cli.replay_dataset):
    parser.error("--replay_frame requires a dataset and a non-negative frame index")
if args_cli.replay_expert_actions and args_cli.replay_frame:
    parser.error("Expert playback starts at frame 0")
if (args_cli.failure_rollout_log is None) != (args_cli.failure_episode is None):
    parser.error("--failure_rollout_log and --failure_episode must be supplied together")
if args_cli.failure_rollout_log and (
    args_cli.failure_episode < 1 or args_cli.replay_dataset or not args_cli.intervention_from_reset
    or args_cli.num_envs != 1 or args_cli.eval_rounds != 1
):
    parser.error("Failure replay requires manual recording, one environment, and one evaluation round")
if args_cli.red_approach_varied and args_cli.approach_block != "red_block":
    parser.error("--red_approach_varied requires --approach_block red_block")
args_cli.approach_varied |= args_cli.red_approach_varied
if args_cli.approach_varied and (
    not args_cli.approach_block or args_cli.approach_pose_deg is not None
    or args_cli.approach_spawn_z or args_cli.failure_rollout_log
):
    parser.error("--approach_varied requires a target block and a random reset without fixed pose offsets")
if args_cli.manual_grasp and not args_cli.place_from_approach:
    parser.error("--manual_grasp requires --place_from_approach")
if args_cli.place_from_approach and (
    args_cli.intervention_goal != "manual-place" or not args_cli.approach_block
    or not args_cli.replay_dataset or args_cli.replay_frame
    or (args_cli.intervention_demos != 1 and not args_cli.place_replay_datasets)
    or args_cli.intervention_resume
    or args_cli.approach_varied or args_cli.replay_expert_actions
):
    parser.error("--place_from_approach requires manual-place, an Approach dataset and one new demo")
if args_cli.held_place and (
    args_cli.intervention_goal != "manual-place" or args_cli.approach_block
    or args_cli.replay_dataset or args_cli.failure_rollout_log
):
    parser.error("--held_place requires manual-place with a random target and no replay")
if args_cli.intervention_goal == "manual-place" and not (
    (args_cli.approach_block or args_cli.held_place)
    and args_cli.intervention_from_reset and args_cli.intervention_repo_id
):
    parser.error("manual-place requires a target block and manual recording from reset")
if args_cli.blue_flat_only and (args_cli.approach_block != "blue_block" or not args_cli.approach_varied):
    parser.error("--blue_flat_only requires varied blue-block recording")
if args_cli.approach_block and (
    args_cli.intervention_goal not in ("green-xy", "manual-place") or not args_cli.intervention_from_reset
    or (args_cli.replay_dataset and not args_cli.place_from_approach)
):
    parser.error("--approach_block requires manual XY recording from reset")
if (not args_cli.approach_block or args_cli.failure_rollout_log) and (
    args_cli.approach_pose_deg is not None or args_cli.approach_spawn_z
):
    parser.error("Approach pose options require --approach_block with a random reset")
if args_cli.intervention_from_reset and not (
    args_cli.intervention_repo_id and (args_cli.replay_dataset or args_cli.failure_rollout_log or args_cli.approach_block or args_cli.held_place)
):
    parser.error("--intervention_from_reset requires a replay scene and an intervention repo ID")
if args_cli.phase_start_step < 0 or (
    args_cli.phase_test and (
        not args_cli.phase_checkpoints or not args_cli.replay_dataset or args_cli.replay_frame
        or (args_cli.phase_test != "approach" and args_cli.phase_start_step == 0)
    )
) or (args_cli.phase_start_step and not args_cli.phase_test):
    parser.error("Phase tests require replay from frame 0 and three checkpoint paths; grasp/place need an expert prefix")
if args_cli.phase_scripted_grasp and (
    not args_cli.phase_checkpoints or args_cli.phase_test or args_cli.phase_stop_after_grasp
):
    parser.error("--phase_scripted_grasp requires stage checkpoints and no isolated phase or grasp-stop mode")
if args_cli.phase_block != "green_block" and not (args_cli.phase_checkpoints and args_cli.phase_scripted_release):
    parser.error("--phase_block red_block requires phase checkpoints and scripted release")
if args_cli.phase_scripted_release and (
    not args_cli.phase_scripted_grasp or args_cli.intervention_repo_id
):
    parser.error("--phase_scripted_release requires scripted grasp and no manual intervention")
if args_cli.phase_stop_after_grasp and (not args_cli.phase_checkpoints or args_cli.phase_test):
    parser.error("--phase_stop_after_grasp requires stage checkpoints and no --phase_test")
if args_cli.phase_checkpoints:
    phase_names = (
        ("approach", "place") if args_cli.phase_scripted_release
        else ("approach",) if args_cli.phase_scripted_grasp
        else ("approach", "grasp") if args_cli.phase_stop_after_grasp
        else ("approach", "grasp", "place")
    )
    if len(args_cli.phase_checkpoints) != len(phase_names):
        parser.error(f"--phase_checkpoints requires paths for: {', '.join(phase_names)}")
if args_cli.intervention_after_grasp and (
    not args_cli.phase_scripted_grasp or not args_cli.intervention_repo_id
    or args_cli.intervention_from_reset
    or args_cli.intervention_goal not in ("green-in-box", "green-over-box-release")
):
    parser.error("--intervention_after_grasp requires scripted grasp and a Place recording goal")
if not 0.0 < args_cli.blue_ready_threshold < 1.0:
    parser.error("--blue_ready_threshold must be between 0 and 1")
if args_cli.blue_ready_head and not args_cli.mixed_place_checkpoints:
    parser.error("--blue_ready_head requires --mixed_place_checkpoints")
if args_cli.mixed_place_checkpoints and (
    args_cli.policy_type != "lerobot-diffusion" or args_cli.num_envs != 1 or args_cli.eval_rounds <= 0
    or args_cli.phase_checkpoints or args_cli.phase_test or args_cli.policy_checkpoint_path
    or args_cli.replay_dataset or args_cli.intervention_repo_id or args_cli.diagnostic_every
):
    parser.error("--mixed_place_checkpoints requires single-env Diffusion evaluation without replay or intervention")
if args_cli.phase_checkpoints and (
    args_cli.policy_type != "lerobot-diffusion" or args_cli.num_envs != 1
    or (args_cli.intervention_repo_id and not args_cli.intervention_after_grasp)
    or args_cli.replay_expert_actions
    or args_cli.diagnostic_every or args_cli.eval_rounds <= 0
    or args_cli.policy_checkpoint_path
):
    parser.error("--phase_checkpoints requires single-env Diffusion evaluation without other control modes")
if not (args_cli.replay_expert_actions or args_cli.intervention_from_reset or args_cli.phase_checkpoints or args_cli.mixed_place_checkpoints) and args_cli.policy_checkpoint_path is None:
    parser.error("--policy_checkpoint_path is required for policy inference")
if args_cli.replay_expert_actions and args_cli.replay_dataset is None:
    parser.error("--replay_expert_actions requires --replay_dataset and --replay_episode")
if args_cli.replay_dataset and (args_cli.num_envs != 1 or args_cli.eval_rounds != 1):
    parser.error("Dataset replay requires --num_envs 1 and --eval_rounds 1")

if args_cli.intervention_resume and not args_cli.intervention_repo_id:
    parser.error("--intervention_resume requires --intervention_repo_id")
if args_cli.intervention_repo_id and (
    args_cli.num_envs != 1 or args_cli.replay_expert_actions
    or args_cli.diagnostic_every or args_cli.intervention_demos <= 0
):
    parser.error("Interventions require one environment, policy inference, and a positive demo count")
app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import inspect
import os
import time
import traceback
from typing import Any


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
from simulator.utils.camera_viewports import setup_dual_viewports
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors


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
    def __init__(self, *, allow_manual_failure=False):
        self.allow_manual_failure = allow_manual_failure
        self.reset()
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            self._on_keyboard_event,
        )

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
        self.fail_state = False

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if self.allow_manual_failure and event.input.name == "F8":
                self.fail_state = True
                return False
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
    ):
        self.device = device
        self.debug_policy_shapes = debug_policy_shapes
        self.state_joint_names = FRANKA_JOINT_NAMES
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
                "shape": (len(self.state_joint_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names],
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
        self, observation_dict: dict, env_index: int
    ) -> dict[str, Any]:
        raw_observation = {
            key: observation_dict[key].cpu().numpy().astype(np.uint8)[env_index]
            for key in self.camera_keys
        }
        task = observation_dict["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = observation_dict["joint_pos"].cpu().numpy()

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call — keeping its internal
        action/observation queues batch-consistent across envs.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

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
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    def get_action(self, observation_dict: dict) -> torch.Tensor:
        num_envs = observation_dict["joint_pos"].shape[0]
        obs_batch = []
        for env_index in range(num_envs):
            raw_observation = self._build_raw_observation(observation_dict, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        observation = self._collate_observations(obs_batch)
        action_tensor = self._predict_lerobot_actions(observation)
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def save_diagnostic_frame(directory, episode, step, sim_time, observation, sequence, env, source):
    """Overlay upcoming commands on the observation cameras."""
    from PIL import Image, ImageDraw, ImageFont
    from rollout_trajectory import overlay_trajectory, predicted_points

    cameras = [
        Image.fromarray(observation[name][0].detach().cpu().numpy().astype(np.uint8))
        for name in ("front", "wrist")
    ]
    measured = observation["joint_pos"][0].detach().cpu().tolist()
    sequence = sequence.detach().cpu().numpy()
    predicted = sequence[0].tolist()
    points = predicted_points(env, measured, sequence)
    visible = [
        overlay_trajectory(camera, env, name, points, sequence[:, 7])
        for name, camera in zip(("front", "wrist"), cameras, strict=True)
    ]
    errors = [target - actual for actual, target in zip(measured[:7], predicted[:7], strict=True)]

    width = sum(image.width for image in cameras)
    image_height = max(image.height for image in cameras)
    panel = Image.new("RGB", (width, image_height + 278), "#141b24")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=18)
    x = 0
    for name, image in zip(("Front camera", "Wrist camera"), cameras, strict=True):
        panel.paste(image, (x, 30))
        draw.text((x + 10, 6), name, font=font, fill="white")
        x += image.width

    gripper = "close" if predicted[7] < 0 else "open"
    lines = [
        f"{source} | Episode {episode} | Step {step} | Simulation time {sim_time:.2f} s",
        "Joint               Measured (rad)      Target (rad)                Target - measured (rad)",
    ]
    lines.extend(
        f"J{joint}                  {actual:+8.3f}             {target:+8.3f}                  {error:+8.3f}"
        for joint, (actual, target, error) in enumerate(
            zip(measured[:7], predicted[:7], errors, strict=True), start=1
        )
    )
    lines.append(
        f"Gripper command: {predicted[7]:+.3f} ({gripper})"
        f"  |  Measured fingers: {measured[7]:.4f}, {measured[8]:.4f} m"
    )
    lines.append(
        f"Action steps 1-{len(sequence)}: blue to red | circle=open, square=close"
        f" | in view: front {visible[0]}, wrist {visible[1]}"
    )
    for row, line in enumerate(lines):
        draw.text((12, image_height + 38 + row * 21), line, font=font, fill="white")

    panel.save(directory / f"ep{episode:03d}_step{step:05d}.png")


def preprocess_obs_dict(obs_dict: dict, language_instruction: str):
    # The simulator recorder reads the original policy observation as tensors.
    return {**obs_dict, "task_description": language_instruction}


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
        "robot_base": asset_pose(env.scene, "robot"),
        "fixed_objects": {name: asset_pose(env.scene, name) for name in getattr(env_cfg, "fixed_object_names", [])},
    }
    if args_cli.mixed_place_checkpoints:
        header["phase_checkpoints"] = args_cli.mixed_place_checkpoints
        header["evaluation_goal"] = "all-blocks-in-box"
        header["approach_gate"] = "blue-ready-classifier" if args_cli.blue_ready_head else "predicted-xy"
        if args_cli.blue_ready_head:
            header["blue_ready_head"] = args_cli.blue_ready_head
            header["blue_ready_threshold"] = args_cli.blue_ready_threshold
    if args_cli.phase_checkpoints:
        header["phase_checkpoints"] = args_cli.phase_checkpoints
        header["phase_block"] = args_cli.phase_block
        if args_cli.phase_scripted_grasp:
            header["evaluation_goal"] = f"{args_cli.phase_block.removesuffix('_block')}-in-box" if args_cli.phase_scripted_release else "green-above-box"
            header["grasp_controller"] = "scripted-descend-close-lift-retry"
            if args_cli.phase_scripted_release:
                header["release_controller"] = "scripted-open-over-box"
        else:
            header["evaluation_goal"] = "green-lift" if args_cli.phase_stop_after_grasp else "green-in-box"
    if args_cli.replay_dataset:
        header["replay_dataset"] = args_cli.replay_dataset
        header["replay_episode"] = args_cli.replay_episode
        header["action_source"] = "expert" if args_cli.replay_expert_actions else "policy"
    writer = RolloutLogWriter(path, header)
    writer.flush()
    print(f"[rollout] per-episode log: {writer.path}", flush=True)

    return writer


def read_replay_frame(dataset_path, episode_index, frame_index, names):
    from pathlib import Path

    import pyarrow.parquet as pq

    root = Path(dataset_path)
    filters = [("episode_index", "=", episode_index)]
    if frame_index is not None:
        filters.append(("frame_index", "=", frame_index))
    frames = pq.read_table(
        root / "data",
        columns=["frame_index", "observation.state", "lighting.rect_light",
                 *(f"object_position.{name}" for name in names)],
        filters=filters,
    )
    if frame_index is None and frames.num_rows:
        frames = frames.sort_by("frame_index").slice(frames.num_rows - 1, 1)
        print(f"[rollout] Selected last Approach frame {frames['frame_index'][0].as_py()}", flush=True)
    if frames.num_rows != 1:
        raise ValueError(f"Expected one frame for episode {episode_index}, frame {frame_index} in {dataset_path}")
    return frames.to_pylist()[0]


def configure_replay(env_cfg, dataset_path, episode_index, frame_index=0):
    """Pin the Toy Blocks reset to the selected recorded frame."""
    from pathlib import Path

    import pyarrow.parquet as pq

    names = ("green_block", "blue_block", "red_block")
    if tuple(env_cfg.tracked_object_names) != names:
        raise ValueError("Dataset replay requires the Toy Blocks collection scene")
    frame = read_replay_frame(dataset_path, episode_index, frame_index, names)
    episodes = pq.read_table(
        Path(dataset_path) / "meta" / "episodes",
        columns=["tasks"],
        filters=[("episode_index", "=", episode_index)],
    )
    if episodes.num_rows != 1:
        raise ValueError(f"Expected one index row for episode {episode_index} in {dataset_path}")
    for name in names:
        getattr(env_cfg.scene, name).init_state.pos = tuple(frame[f"object_position.{name}"])
    env_cfg.scene.robot.init_state.joint_pos = dict(
        zip(FRANKA_JOINT_NAMES, frame["observation.state"], strict=True)
    )

    intensity, temperature = frame["lighting.rect_light"]
    events = [event for event in vars(env_cfg.events).values() if hasattr(event, "params")]
    (object_event,) = [event for event in events if "pose_ranges" in event.params]
    (light_event,) = [
        event for event in events
        if "intensity_range" in event.params and event.params["asset_cfg"].name == "rect_light"
    ]
    object_event.params["pose_ranges"] = {name: {} for name in names}
    light_event.params["intensity_range"] = (intensity, intensity)
    light_event.params["color_temperature_range"] = (temperature, temperature)
    return episodes["tasks"][0].as_py()[0]


def configure_failure_replay(env_cfg, log_path, episode_number, *, block_name="green_block"):
    """Pin recorded object positions and lighting for manual expert recollection."""
    import json
    from pathlib import Path

    with Path(log_path).open() as log:
        for line in log:
            row = json.loads(line)
            if row.get("type") == "episode" and row["episode"] == episode_number - 1:
                break
        else:
            raise ValueError(f"Episode {episode_number} is missing from {log_path}")
    if row.get("status") != "failed" or row.get("failure_reason") != "manual_f8":
        raise ValueError(f"Episode {episode_number} was not marked failed with F8")

    names = ("green_block", "blue_block", "red_block")
    if tuple(getattr(env_cfg, "tracked_object_names", ())) != names:
        raise ValueError("Failure replay requires the Toy Blocks collection scene")
    factors = row["factors"]
    for name in names:
        getattr(env_cfg.scene, name).init_state.pos = tuple(factors["object_position"][name])
    events = [event for event in vars(env_cfg.events).values() if hasattr(event, "params")]
    (object_event,) = [event for event in events if "pose_ranges" in event.params]
    object_event.params["pose_ranges"] = {name: {} for name in names}
    if "rect_light" in factors.get("lighting", {}):
        intensity, temperature = factors["lighting"]["rect_light"]
        (light_event,) = [
            event for event in events
            if "intensity_range" in event.params and event.params["asset_cfg"].name == "rect_light"
        ]
        light_event.params["intensity_range"] = (intensity, intensity)
        light_event.params["color_temperature_range"] = (temperature, temperature)
    print(f"[rollout] replaying F8 failure {episode_number}: {block_name} XYZ={factors['object_position'][block_name]}", flush=True)
    return row.get("instruction")


def load_expert_actions(dataset_path, episode_index):
    from pathlib import Path

    import pyarrow.parquet as pq

    frames = pq.read_table(
        Path(dataset_path) / "data",
        columns=["frame_index", "action"],
        filters=[("episode_index", "=", episode_index)],
    ).sort_by("frame_index")
    if frames.num_rows == 0 or frames["frame_index"].to_pylist() != list(range(frames.num_rows)):
        raise ValueError(f"Episode {episode_index} has missing or noncontiguous action frames")
    return torch.tensor(frames["action"].to_pylist(), dtype=torch.float32)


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
    phase_success = None
    intervention_success = None
    if args_cli.phase_checkpoints or args_cli.mixed_place_checkpoints or args_cli.intervention_repo_id:
        if "green_block" not in getattr(env_cfg, "tracked_object_names", ()):
            raise ValueError("Phase routing and interventions require the Toy Blocks scene")
        success_term = env_cfg.terminations.success
        if args_cli.phase_checkpoints or args_cli.mixed_place_checkpoints:
            phase_success = success_term.params
            env_cfg.terminations.success = None
        if args_cli.intervention_repo_id:
            intervention_success = success_term
    if args_cli.intervention_repo_id:
        env_cfg.terminations.success = None
        env_cfg.terminations.time_out = None
        if args_cli.intervention_from_reset:
            env_cfg.events.reset_all.params["reset_joint_targets"] = True
    else:
        env_cfg.recorders = None
    if args_cli.approach_block:
        from math import radians

        (object_event,) = [
            event for event in vars(env_cfg.events).values()
            if hasattr(event, "params") and "pose_ranges" in event.params
        ]
        ranges = object_event.params["pose_ranges"][args_cli.approach_block]
        for axis, value in zip(("roll", "pitch", "yaw"), args_cli.approach_pose_deg or (0, 0, 0)):
            ranges[axis] = (radians(value), radians(value))
        ranges["z"] = (args_cli.approach_spawn_z, args_cli.approach_spawn_z)
    if args_cli.replay_dataset:
        replay_instruction = configure_replay(
            env_cfg, args_cli.replay_dataset, args_cli.replay_episode,
            None if args_cli.place_from_approach else args_cli.replay_frame,
        )
        if args_cli.policy_language_instruction is None:
            args_cli.policy_language_instruction = replay_instruction
        print(
            f"[rollout] replay initial conditions: {args_cli.replay_dataset},"
            f" episode {args_cli.replay_episode}, frame {'last' if args_cli.place_from_approach else args_cli.replay_frame}",
            flush=True,
        )
    if args_cli.failure_rollout_log:
        replay_instruction = configure_failure_replay(
            env_cfg, args_cli.failure_rollout_log, args_cli.failure_episode,
            block_name=args_cli.approach_block or "green_block",
        )
        if args_cli.policy_language_instruction is None:
            args_cli.policy_language_instruction = replay_instruction
    if args_cli.diagnostic_every or (args_cli.intervention_repo_id and args_cli.intervention_frame == "wrist"):
        # The moving wrist camera otherwise caches its pose at reset.
        env_cfg.scene.wrist.update_latest_camera_pose = True
    if args_cli.diagnostic_every:
        env_cfg.scene.front.update_latest_camera_pose = True

    if args_cli.phase_scripted_grasp or args_cli.place_from_approach or args_cli.mixed_place_checkpoints:
        from isaaclab.sensors import ContactSensorCfg

        env_cfg.scene.robot.spawn = env_cfg.scene.robot.spawn.replace(activate_contact_sensors=True)
        table_path = env_cfg.scene.table.prim_path
        for side in ("left", "right"):
            setattr(
                env_cfg.scene,
                f"{side}_finger_table_contact",
                ContactSensorCfg(
                    prim_path=f"{env_cfg.scene.robot.prim_path}/panda_{side}finger",
                    filter_prim_paths_expr=[table_path, f"{table_path}/.*"],
                ),
            )

    env_cfg.num_rerenders_on_reset = 5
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
        obs_dict, _ = env.reset()
        if not args_cli.intervention_repo_id:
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
    policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction)
    camera_infos = get_camera_infos(env, policy_obs_dict)
    print(
        f"[rollout] camera_infos = {camera_infos}; loading policy...",
        flush=True,
    )

    phase_prefix = None
    if args_cli.phase_test and args_cli.phase_start_step:
        phase_prefix = load_expert_actions(args_cli.replay_dataset, args_cli.replay_episode).to(env.device)
        if args_cli.phase_start_step >= len(phase_prefix):
            raise ValueError("The expert prefix must end before the last recorded action")
    expert_actions = None
    policy = None
    if args_cli.replay_expert_actions:
        expert_actions = load_expert_actions(args_cli.replay_dataset, args_cli.replay_episode).to(env.device)
        print(f"[rollout] loaded {len(expert_actions)} recorded expert actions", flush=True)
    elif args_cli.mixed_place_checkpoints:
        from diffusion_xyz_supervision import GeometryPredictor
        from train_approach_ready import ReadyToDescendPredictor
        from rollout_phases import GreenBlockPhases, MixedBlockPhases

        checkpoints = args_cli.mixed_place_checkpoints
        models = [
            LeRobotSyncPolicy(
                policy_type="diffusion", pretrained_name_or_path=checkpoint,
                camera_infos=camera_infos, actions_per_chunk=args_cli.policy_action_horizon,
                device=args_cli.device, debug_policy_shapes=args_cli.debug_policy_shapes,
            )
            for checkpoint in checkpoints
        ]
        controllers = []
        for block, model, checkpoint in zip(
            ("blue_block", "red_block", "green_block"), models[:3], checkpoints[:3], strict=True
        ):
            def prepare(obs, model=model):
                return model._prepare_observation(model._build_raw_observation(obs, 0))

            if block == "blue_block" and args_cli.blue_ready_head:
                ready = ReadyToDescendPredictor(model.policy, args_cli.blue_ready_head)

                def predict_ready(obs, prepare=prepare, ready=ready):
                    return ready(prepare(obs))[0].item()

                predict_xy = None
            else:
                geometry = GeometryPredictor(model.policy, checkpoint)

                def predict_xy(obs, prepare=prepare, geometry=geometry):
                    return geometry(prepare(obs))["xy_error_m"][0].item()

                predict_ready = None
            controllers.append(GreenBlockPhases(
                env, {"approach": model, "place": models[-1]}, phase_success,
                scripted_grasp=True, scripted_release=True, block_name=block,
                xy_predictor=predict_xy, ready_predictor=predict_ready,
                ready_threshold=args_cli.blue_ready_threshold,
            ))
        policy = MixedBlockPhases(controllers)
    elif args_cli.phase_checkpoints:
        from rollout_phases import GreenBlockPhases

        stage_policies = {
            stage: LeRobotSyncPolicy(
                policy_type="diffusion", pretrained_name_or_path=checkpoint,
                camera_infos=camera_infos, actions_per_chunk=args_cli.policy_action_horizon,
                device=args_cli.device, debug_policy_shapes=args_cli.debug_policy_shapes,
            )
            for stage, checkpoint in zip(
                phase_names, args_cli.phase_checkpoints, strict=True
            )
            if args_cli.phase_test is None or stage == args_cli.phase_test
        }
        policy = GreenBlockPhases(
            env, stage_policies, phase_success, test_phase=args_cli.phase_test,
            stop_after_grasp=args_cli.phase_stop_after_grasp, scripted_grasp=args_cli.phase_scripted_grasp,
            scripted_release=args_cli.phase_scripted_release,
            block_name=args_cli.phase_block,
        )
    elif not args_cli.intervention_from_reset:
        policy = LeRobotSyncPolicy(
            policy_type=get_policy_type(args_cli.policy_type),
            pretrained_name_or_path=args_cli.policy_checkpoint_path,
            camera_infos=camera_infos,
            actions_per_chunk=args_cli.policy_action_horizon,
            device=args_cli.device,
            debug_policy_shapes=args_cli.debug_policy_shapes,
        )

    rate_limiter = RateLimiter(args_cli.step_hz)
    if args_cli.intervention_repo_id:
        from rollout_intervention import run_interventions

        replay_starts = None
        if args_cli.place_replay_datasets:
            names = ("blue_block", "red_block", "green_block")
            per_color = args_cli.intervention_demos // len(names)
            replay_starts = [
                (name, episode, read_replay_frame(path, episode, None, names))
                for name, path in zip(names, args_cli.place_replay_datasets, strict=True)
                for episode in range(args_cli.replay_episode, args_cli.replay_episode + per_color)
            ]
        setup_dual_viewports()
        run_interventions(
            env, obs_dict, policy, instructions, rate_limiter,
            simulation_app, args_cli, intervention_success, replay_starts=replay_starts,
        )
        return

    controller = Controller(allow_manual_failure=env.num_envs == 1)
    if controller.allow_manual_failure:
        print("[Evaluation] F8: mark the current episode as failed and advance", flush=True)

    setup_dual_viewports()


    # Parallel evaluation runs `num_envs` episodes per synchronized round. All
    # envs reset together, step in lockstep on a batched policy call, and the
    # policy is reset at each round boundary so its internal queues never mix
    # state across episodes. IsaacLab auto-resets an env once it terminates, so
    # we latch each env's FIRST outcome (success vs. time out) via `done_mask`
    # and ignore any further activity until the round ends.
    num_envs = env.num_envs
    diagnostic_dir = rollout_log.path.with_suffix("")
    if args_cli.diagnostic_every:
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        print(f"[rollout] diagnostic frames: {diagnostic_dir}", flush=True)

    success_count, episodes_done = 0, 0
    # The first round starts from the reset above, which already produced obs_dict.
    needs_reset = False
    while simulation_app.is_running():
        if max_episode_count > 0 and episodes_done >= max_episode_count:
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
                obs_dict, _ = env.reset()
        needs_reset = True
        # Initial positions and lighting of this round's episodes, right after the reset randomized them.
        with torch.inference_mode():
            round_factors = start_factors(env.scene, env_cfg, range(batch))
        language_instruction = instructions()
        if policy is not None:
            policy.reset()
        controller.reset()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        success_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        step = 0
        next_diagnostic_step = 0
        failure_reason = None

        while simulation_app.is_running():
            with torch.inference_mode():
                if controller.fail_state:
                    failure_reason = "manual_f8"
                    block_start = round_factors[0]["object_position"].get(args_cli.phase_block)
                    if block_start is not None:
                        print(f"[Evaluation] {args_cli.phase_block} start XYZ (env-local metres): {block_start}", flush=True)
                    success_mask.fill_(False)
                    done_mask.fill_(True)
                    print(f"[Evaluation] episode {episodes_done + 1} manually marked failed (F8)", flush=True)
                    break
                if controller.reset_state:
                    controller.reset()
                    break

                policy_obs_dict = preprocess_obs_dict(
                    obs_dict["policy"], language_instruction
                )
                if args_cli.phase_test and step == args_cli.phase_start_step:
                    previous_gripper = (
                        phase_prefix[step - 1, 7].item() if step else 1.0
                    )
                    policy.begin_test(previous_gripper)
                if phase_prefix is not None and step < args_cli.phase_start_step:
                    actions = phase_prefix[step:step + 1]
                    capture = False
                elif expert_actions is not None:
                    if step == len(expert_actions):
                        print("[rollout] expert action sequence finished", flush=True)
                        break
                    horizon = args_cli.policy_action_horizon or 8
                    actions = expert_actions[step:step + 1]
                    sequence = expert_actions[step:step + horizon]
                    capture = args_cli.diagnostic_every and step >= next_diagnostic_step
                    source = "Expert replay"
                else:
                    capture = (
                        args_cli.diagnostic_every
                        and step >= next_diagnostic_step
                        and not policy.policy._queues[ACTION]
                    )
                    actions = policy.get_action(policy_obs_dict).to(env.device)
                    if capture:
                        remaining = [
                            policy.postprocessor(target).to(env.device)
                            for target in policy.policy._queues[ACTION]
                        ]
                        sequence = torch.cat([actions, *remaining], dim=0)
                    source = "Diffusion"
                if (args_cli.phase_checkpoints or args_cli.mixed_place_checkpoints) and (policy.succeeded or policy.failed):
                    success_mask.fill_(policy.succeeded)
                    done_mask.fill_(True)
                    break
                if capture:
                    save_diagnostic_frame(
                        diagnostic_dir, episodes_done + 1, step, step * env.step_dt,
                        policy_obs_dict, sequence, env, source,
                    )
                    next_diagnostic_step = step + args_cli.diagnostic_every
                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)
                step += 1

                newly_done = (reset_terminated | reset_time_outs) & ~done_mask
                # A success DoneTerm reports via `terminated`; time out via `truncated`.
                success_mask |= reset_terminated & newly_done
                done_mask |= reset_terminated | reset_time_outs
                if bool(done_mask.all()):
                    break
                if rate_limiter:
                    rate_limiter.sleep(env)

        for e in range(batch):
            status = "succeeded" if success_mask[e] else "failed" if done_mask[e] else "aborted"
            instruction = language_instruction[e] if isinstance(language_instruction, list) else language_instruction
            rollout_log.write_episode(
                episodes_done + e, status, round_factors[e], instruction, failure_reason=failure_reason
            )
        rollout_log.flush()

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
