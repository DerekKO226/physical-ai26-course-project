"""
References: https://github.com/LightwheelAI/leisaac
Unified data generation script using state machines.

Selects the state machine for --task and runs --num_demos episodes. The task's
reset events randomize the object positions at the start of every episode.

With --num_envs N, the N envs run one episode each per round, in lockstep
(the state machine steps all envs together and the round ends when it is
done). Each env's episode is judged and recorded on its own: a round records
the envs that succeeded. --num_demos counts episodes over all envs and is
rounded up to whole rounds.

Usage:
    python scripts/datagen/generate.py \
        --task HCIS-CupStacking-SingleArm-v0 --num_demos 10 \
        --num_envs 1 --device cuda --enable_cameras \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id <hf_user>/cup_stacking
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import os
import signal
import time

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="State machine data generation for LeIsaac tasks.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed for the environment.")
parser.add_argument("--record", action="store_true", help="Whether to enable record function.")
parser.add_argument("--step_hz", type=int, default=60, help="Environment stepping rate in Hz.")
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/dataset.hdf5", help="File path to export recorded demos."
)
parser.add_argument("--resume", action="store_true", help="Whether to resume recording in the existing dataset file.")
parser.add_argument(
    "--num_demos",
    type=int,
    default=0,
    help="Number of episodes to run (successful or not).",
)
parser.add_argument(
    "--attempt_log",
    type=str,
    default=None,
    help=(
        "If set, append one JSON line per attempt (successful or not) to this file: start and end cup poses,"
        " success, and a coarse failure reason. Cup Stacking and Toy Blocks Collection."
    ),
)
parser.add_argument(
    "--attempt_video_dir",
    type=str,
    default=None,
    help="If set, write one mp4 (front | wrist camera, 30 fps, half size) per attempt, successful or not.",
)
parser.add_argument("--quality", action="store_true", help="Whether to enable quality render mode.")
parser.add_argument("--use_lerobot_recorder", action="store_true", help="Whether to use lerobot recorder.")
parser.add_argument("--lerobot_dataset_repo_id", type=str, default=None, help="Lerobot Dataset repository ID.")
parser.add_argument("--lerobot_dataset_fps", type=int, default=60, help="Lerobot Dataset frames per second (one frame per env.step at 60 Hz).")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.managers import EnhanceDatasetExportMode, StreamingRecorderManager

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
from simulator.datagen.state_machine.cutlery_arrangement import CutleryArrangementStateMachine
from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine

# Maps gym task id → (StateMachineClass, device_type)
TASK_REGISTRY = {
    "HCIS-CupStacking-SingleArm-v0": (CupStackingStateMachine, "keyboard"),
    "HCIS-ToyBlocksCollection-SingleArm-v0": (ToyBlocksCollectionStateMachine, "keyboard"),
    "HCIS-CutleryArrangement-SingleArm-v0": (CutleryArrangementStateMachine, "keyboard"),
}

class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        """Attempt to sleep at the specified rate in hz."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def auto_terminate(env: ManagerBasedRLEnv | DirectRLEnv, success: bool | torch.Tensor):
    """Set the success term the recorder reads at the next reset: one bool for every env, or a (num_envs,) mask."""
    if isinstance(success, torch.Tensor):
        mask = success.to(device=env.device, dtype=torch.bool).clone()
    else:
        mask = torch.full((env.num_envs,), bool(success), dtype=torch.bool, device=env.device)
    if hasattr(env, "termination_manager"):
        if "success" not in env.termination_manager.active_terms:
            return  # not recording: success term was removed in the env cfg
        env.termination_manager.set_term_cfg("success", TerminationTermCfg(func=lambda env: mask))
        env.termination_manager.compute()
    elif hasattr(env, "_get_dones"):
        env.cfg.return_success_status = bool(mask.all().item())


def _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name):
    """Configure termination and recorder settings on env_cfg."""
    if is_direct_env:
        env_cfg.never_time_out = True
        env_cfg.auto_terminate = True
    else:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None

    if args_cli.record:
        if args_cli.use_lerobot_recorder:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        else:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_ALL_RESUME
                assert os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file does not exist, please don't use '--resume' if you want to record a new dataset"
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
                assert not os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file already exists, please use '--resume' to resume recording"
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_file_name
        if is_direct_env:
            env_cfg.return_success_status = False
        else:
            if not hasattr(env_cfg.terminations, "success"):
                setattr(env_cfg.terminations, "success", None)
            env_cfg.terminations.success = TerminationTermCfg(
                func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            )
    else:
        env_cfg.recorders = None


def _replace_recorder_manager(env, env_cfg, args_cli):
    """Replace the default recorder manager with streaming or lerobot recorder."""
    del env.recorder_manager
    if args_cli.use_lerobot_recorder:
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from simulator.utils.lerobot_recorder import LeRobotRecorderManager

        dataset_cfg = LeRobotDatasetCfg(
            repo_id=args_cli.lerobot_dataset_repo_id,
            fps=args_cli.lerobot_dataset_fps,
        )
        env.recorder_manager = LeRobotRecorderManager(env_cfg.recorders, dataset_cfg, env)
    else:
        env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
        env.recorder_manager.flush_steps = 100
        env.recorder_manager.compression = "lzf"


# z below which a task object is considered to have fallen off the table.
# Objects sit at object_z ≈ 0.05; anything under the table surface trips this.
_FALL_THRESHOLD_Z: float = 0.0


def _any_object_fell(env, object_names, z_threshold: float) -> bool:
    """Return True if any named scene object has root_pos_w.z below z_threshold."""
    for name in object_names:
        try:
            obj = env.scene[name]
        except KeyError:
            continue
        if torch.any(obj.data.root_pos_w[:, 2] < z_threshold).item():
            return True
    return False


class AttemptLog:
    """Per-attempt record for Cup Stacking: where the cups started, how it ended, and why it failed."""

    def __init__(self, path):
        import json

        self._json = json
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._file = open(path, "a")
        self._start = None

    @staticmethod
    def _poses(env):
        blue = env.scene["blue_cup"].data
        pink = env.scene["pink_cup"].data
        return blue.root_pos_w.clone(), pink.root_pos_w.clone(), pink.root_quat_w.clone()

    def start(self, env):
        blue, pink, _ = self._poses(env)
        self._start = (blue, pink)
        self._blue_max_z = blue[:, 2].clone()
        self._blue_min_z = blue[:, 2].clone()

    def step(self, env):
        if self._start is not None:
            z = env.scene["blue_cup"].data.root_pos_w[:, 2]
            self._blue_max_z = torch.maximum(self._blue_max_z, z)
            # The cups spawn slightly above the table and settle, so lift is measured from the lowest point.
            self._blue_min_z = torch.minimum(self._blue_min_z, z)

    def end(self, env, attempt_idx, successes, fell):
        """Write one line per env. Call before env.reset(), with the success list from the state machine."""
        if self._start is None:
            return
        blue0, pink0 = self._start
        blue, pink, pink_q = self._poses(env)
        origin = env.scene.env_origins
        # z component of the pink cup's up axis; 1 = upright.
        pink_up = 1.0 - 2.0 * (pink_q[:, 1] ** 2 + pink_q[:, 2] ** 2)
        for e, ok in enumerate(successes):
            lift = float(self._blue_max_z[e] - self._blue_min_z[e])
            pink_moved = float(torch.linalg.norm(pink[e, :2] - pink0[e, :2]))
            if ok:
                reason = "success"
            elif fell:
                reason = "object_fell"
            elif lift < 0.05:
                reason = "grasp_missed"
            elif pink_up[e] < 0.9 or pink_moved > 0.02:
                reason = "pink_disturbed"
            else:
                reason = "place_missed"
            rec = {
                "attempt": attempt_idx + e,
                "success": bool(ok),
                "reason": reason,
                "blue_start": (blue0[e] - origin[e]).tolist(),
                "pink_start": (pink0[e] - origin[e]).tolist(),
                "blue_end": (blue[e] - origin[e]).tolist(),
                "pink_end": (pink[e] - origin[e]).tolist(),
                "blue_lift": lift,
                "pink_moved": pink_moved,
                "pink_up": float(pink_up[e]),
            }
            self._file.write(self._json.dumps(rec) + "\n")
        self._file.flush()
        self._start = None


class BlocksAttemptLog:
    """Per-attempt record for Toy Blocks Collection: for each block, whether it was lifted,
    whether it ever reached the box, and where it ended. The reason names the first block
    (in placing order) that is not in the box at the end."""

    _BLOCKS = ("green_block", "blue_block", "red_block")
    # Success footprint of the box, in the box frame (same numbers as the state machine).
    _X = (-0.1425, 0.1332)
    _Y = (-0.0959, 0.0932)
    _Z = (0.0, 0.11)

    def __init__(self, path):
        import json

        self._json = json
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._file = open(path, "a")
        self._start = None

    def _in_box(self, env, p):
        b = env.scene["storage_box"].data.root_pos_w
        d = p - b
        return (
            (d[:, 0] > self._X[0]) & (d[:, 0] < self._X[1])
            & (d[:, 1] > self._Y[0]) & (d[:, 1] < self._Y[1])
            & (d[:, 2] > self._Z[0]) & (d[:, 2] < self._Z[1])
        )

    def start(self, env):
        self._start = {n: env.scene[n].data.root_pos_w.clone() for n in self._BLOCKS}
        self._max_z = {n: p[:, 2].clone() for n, p in self._start.items()}
        self._min_z = {n: p[:, 2].clone() for n, p in self._start.items()}
        self._ever_in = {n: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) for n in self._BLOCKS}
        self._grasp = {n: {} for n in self._BLOCKS}

    @staticmethod
    def _yaw(q):
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _grasp_snapshot(self, env, sm, tag):
        """Hand vs block at the start of the grasp phase (fingers start closing) and at its end."""
        n = self._BLOCKS[sm._current_object_idx]
        robot = env.scene["robot"]
        ee = sm._ee_pos_w(robot)
        blk = env.scene[n].data
        d_yaw = self._yaw(sm._ee_quat_w(robot)) - self._yaw(blk.root_quat_w)
        d_yaw = torch.atan2(torch.sin(d_yaw), torch.cos(d_yaw))
        snap = {
            "ee_minus_block_xy": (ee[:, :2] - blk.root_pos_w[:, :2]).tolist(),
            "ee_minus_block_z": (ee[:, 2] - blk.root_pos_w[:, 2]).tolist(),
            "hand_minus_block_yaw": d_yaw.tolist(),
            "block_yaw": self._yaw(blk.root_quat_w).tolist(),
        }
        if tag == "close_start" and sm._gripper_down_yaw_offset_w is not None:
            snap["yaw_jitter"] = sm._gripper_down_yaw_offset_w.tolist()
        self._grasp[n][tag] = snap

    def step(self, env, sm=None):
        if self._start is None:
            return
        if sm is not None and sm._step_count == 0 and not sm.is_episode_done:
            phase = sm._event % 7
            if phase == 2:
                self._grasp_snapshot(env, sm, "close_start")
            elif phase == 3:
                self._grasp_snapshot(env, sm, "close_end")
        for n in self._BLOCKS:
            p = env.scene[n].data.root_pos_w
            self._max_z[n] = torch.maximum(self._max_z[n], p[:, 2])
            self._min_z[n] = torch.minimum(self._min_z[n], p[:, 2])
            self._ever_in[n] |= self._in_box(env, p)

    def end(self, env, attempt_idx, successes, fell):
        if self._start is None:
            return
        origin = env.scene.env_origins
        reasons = []
        for e, ok in enumerate(successes):
            blocks = {}
            reason = "success" if ok else ("object_fell" if fell else "unknown")
            for n in self._BLOCKS:
                p = env.scene[n].data.root_pos_w
                lift = float(self._max_z[n][e] - self._min_z[n][e])
                in_box = bool(self._in_box(env, p)[e])
                ever = bool(self._ever_in[n][e])
                blocks[n] = {
                    "start": (self._start[n][e] - origin[e]).tolist(),
                    "end": (p[e] - origin[e]).tolist(),
                    "lift": lift,
                    "in_box": in_box,
                    "ever_in_box": ever,
                    "grasp": {
                        tag: {k: v[e] for k, v in snap.items()} for tag, snap in self._grasp[n].items()
                    },
                }
                if not ok and not fell and reason == "unknown" and not in_box:
                    color = n.split("_")[0]
                    if ever:
                        reason = f"{color}:knocked_out"
                    elif lift < 0.10:
                        # A placed block is lifted ~0.2 m; a small lift means it slipped out right after the grasp.
                        reason = f"{color}:grasp_slipped" if lift >= 0.03 else f"{color}:grasp_missed"
                    else:
                        reason = f"{color}:placed_outside"
            rec = {"attempt": attempt_idx + e, "success": bool(ok), "reason": reason, "blocks": blocks}
            self._file.write(self._json.dumps(rec) + "\n")
            reasons.append(reason)
        self._file.flush()
        self._start = None
        return reasons


def _on_episode_done(
    env,
    sm,
    args_cli,
    episodes,
    next_episode_idx,
    resume_recorded_demo_count,
    current_recorded_demo_count,
    start_record_state,
):
    """Handle end-of-episode logic.

    Returns (next_episode_idx, current_recorded_demo_count, start_record_state, should_break,
    success per env as a list of bools).
    """
    total_episodes = len(episodes)

    try:
        success_mask = sm.success_mask(env).bool()
    except Exception as e:
        print("Success check failed:", e)
        success_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    successes = success_mask.tolist()
    success = any(successes)

    if env.num_envs == 1:
        print("Episode success!" if success else "Episode failed!")
    else:
        print(f"Round done: {sum(successes)}/{env.num_envs} envs succeeded "
              f"(envs {[i for i, ok in enumerate(successes) if ok]}).")

    if start_record_state:
        if args_cli.record:
            print("Stop Recording!!!")
        start_record_state = False

    if args_cli.record and success:
        auto_terminate(env, success_mask)
        current_recorded_demo_count += sum(successes)
    else:
        auto_terminate(env, False)

    if (
        args_cli.record
        and env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        > current_recorded_demo_count
    ):
        current_recorded_demo_count = (
            env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        )
        print(f"Recorded {current_recorded_demo_count} successful demonstrations.")

    # RecorderManager exports the episode from its pre-reset hook.  In
    # particular, LeRobotRecorderManager.finalize() only finalizes the dataset
    # writer; it does not export an episode that never reached reset.  Always
    # reset here, including after the final attempt, so the final successful
    # episode is flushed to parquet/video before leaving the loop.
    env.reset()
    sm.reset()
    auto_terminate(env, False)

    # This round ran episodes next_episode_idx .. next_episode_idx + num_envs - 1.
    if next_episode_idx + env.num_envs - 1 >= total_episodes:
        print(f"Completed all {total_episodes} episodes. Exiting the app.")
        return next_episode_idx, current_recorded_demo_count, start_record_state, True, successes

    next_episode_idx += env.num_envs

    return next_episode_idx, current_recorded_demo_count, start_record_state, False, successes


def main():
    """Run a state machine in a LeIsaac manipulation environment."""
    task_name = args_cli.task
    if task_name not in TASK_REGISTRY:
        raise ValueError(
            f"Task '{task_name}' is not registered in TASK_REGISTRY.\nAvailable tasks: {list(TASK_REGISTRY.keys())}"
        )
    SMClass, device = TASK_REGISTRY[task_name]

    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    env_cfg = parse_env_cfg(task_name, device=args_cli.device, num_envs=args_cli.num_envs)
    # Same action space, gravity and gripper settings as scripts/rollout.py.
    env_cfg.use_teleop_device(device)
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int(time.time())

    if args_cli.num_demos <= 0:
        raise ValueError("--num_demos must be greater than 0.")
    episodes = list(range(args_cli.num_demos))

    is_direct_env = "Direct" in task_name
    _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name)

    env: ManagerBasedRLEnv | DirectRLEnv = gym.make(task_name, cfg=env_cfg).unwrapped

    if args_cli.record:
        _replace_recorder_manager(env, env_cfg, args_cli)

    rate_limiter = RateLimiter(args_cli.step_hz)

    if hasattr(env, "initialize"):
        env.initialize()

    # one-time state machine setup (e.g. FK calibration)
    sm = SMClass()
    sm.setup(env)
    env.reset()
    sm.reset()

    fall_check_object_names = tuple(getattr(sm, "task_object_names", ()))

    resume_recorded_demo_count = 0
    if args_cli.record and args_cli.resume:
        resume_recorded_demo_count = env.recorder_manager._dataset_file_handler.get_num_episodes()
        print(f"Resume recording from existing dataset file with {resume_recorded_demo_count} demonstrations.")
    current_recorded_demo_count = resume_recorded_demo_count

    next_episode_idx = min(resume_recorded_demo_count, len(episodes))
    if next_episode_idx >= len(episodes):
        print(f"Resume count {next_episode_idx} ≥ total episodes {len(episodes)}; nothing to do.")
        env.close()
        simulation_app.close()
        return
    next_episode_idx += 1

    start_record_state = False
    interrupted = False

    def signal_handler(signum, frame):
        """Handle SIGINT (Ctrl+C) signal."""
        nonlocal interrupted
        interrupted = True
        print("\n[INFO] KeyboardInterrupt (Ctrl+C) detected. Cleaning up resources...")

    original_sigint_handler = signal.signal(signal.SIGINT, signal_handler)
    cnt = 1
    success_ID = []
    attempt_log = None
    if args_cli.attempt_log:
        attempt_log = BlocksAttemptLog(args_cli.attempt_log) if "storage_box" in env.scene.keys() else AttemptLog(args_cli.attempt_log)
    video_frames = [[] for _ in range(env.num_envs)] if args_cli.attempt_video_dir else None
    video_step = 0
    fell = False
    try:
        while simulation_app.is_running() and not simulation_app.is_exiting() and not interrupted:
            with torch.inference_mode():
                if sm.is_episode_done:
                    end_reasons = None
                    if attempt_log is not None:
                        # The state machine's success check, before _on_episode_done resets the env.
                        try:
                            end_successes = sm.success_mask(env).bool().tolist()
                        except Exception:
                            end_successes = [False] * env.num_envs
                        end_reasons = attempt_log.end(env, cnt - 1, end_successes, fell)
                    fell = False
                    (
                        next_episode_idx,
                        current_recorded_demo_count,
                        start_record_state,
                        should_break,
                        successes,
                    ) = _on_episode_done(
                        env,
                        sm,
                        args_cli,
                        episodes,
                        next_episode_idx,
                        resume_recorded_demo_count,
                        current_recorded_demo_count,
                        start_record_state,
                    )
                    if video_frames is not None:
                        import imageio

                        os.makedirs(args_cli.attempt_video_dir, exist_ok=True)
                        for e, ok in enumerate(successes):
                            if not video_frames[e]:
                                continue
                            tag = "success" if ok else "fail"
                            if attempt_log is not None and end_reasons:
                                tag = end_reasons[e].replace(":", "-")
                            imageio.mimwrite(
                                os.path.join(args_cli.attempt_video_dir, f"att{cnt + e:03d}_{tag}.mp4"),
                                video_frames[e],
                                fps=30,
                            )
                        video_frames = [[] for _ in range(env.num_envs)]
                        video_step = 0
                    for success in successes:
                        if success:
                            print(f"\033[92m[Data Usage]{cnt}/{len(episodes)} success.\033[0m")
                            success_ID.append(cnt)
                        else:
                            print(f"\033[91m[Data Usage]{cnt}/{len(episodes)} fail.\033[0m")
                        cnt += 1
                    if should_break:
                        break
                else:
                    if not start_record_state:
                        if args_cli.record:
                            print("Start Recording!!!")
                        start_record_state = True
                        if attempt_log is not None:
                            attempt_log.start(env)

                    sm.pre_step(env)
                    actions = sm.get_action(env)
                    step_out = env.step(actions)
                    if video_frames is not None:
                        if video_step % 2 == 0:
                            cams = step_out[0]["policy"]
                            for e in range(env.num_envs):
                                video_frames[e].append(
                                    np.concatenate(
                                        [cams[k][e, ::2, ::2].cpu().numpy().astype(np.uint8) for k in ("front", "wrist")],
                                        axis=1,
                                    )
                                )
                        video_step += 1
                    sm.advance()
                    if attempt_log is not None:
                        attempt_log.step(env, sm) if isinstance(attempt_log, BlocksAttemptLog) else attempt_log.step(env)

                    if fall_check_object_names and _any_object_fell(
                        env, fall_check_object_names, _FALL_THRESHOLD_Z
                    ):
                        print(
                            "[INFO] Task object fell off the table; aborting this "
                            "episode and skipping to next."
                        )
                        sm._episode_done = True
                        fell = True

                if rate_limiter:
                    rate_limiter.sleep(env)

            if interrupted:
                break
    except Exception as e:
        import traceback

        print(f"\n[ERROR] An error occurred: {e}\n")
        traceback.print_exc()
        print("[INFO] Cleaning up resources...")
    finally:
        signal.signal(signal.SIGINT, original_sigint_handler)
        if args_cli.record and hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        env.close()
        simulation_app.close()

    print(f"Successful episodes: {success_ID}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
