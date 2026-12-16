"""Measure the color-sorting state machine's success rate and where it fails (no recording).

Runs --num_episodes episodes and writes one JSON line per episode to --out: the colors, and per block its start
position, target bin, how high it was lifted, grasp details, and which bin it ended in. Per block, a failure is

- missed:    never lifted (grasp missed or slipped right away);
- dropped:   lifted but ended in no bin (lost during transport or placing);
- wrong_bin: ended in a bin of another color (a state machine bug: it always aims at the right bin).

State machine constants can be overridden with --sm_const NAME=VALUE (Python literal), as for generate.py.
Keep --seed and --num_envs fixed when comparing runs: together they fix the episode sequence.

Usage (Windows, simulator environment):
    python scripts/advanced/diagnose_color_sorting.py --num_episodes 16 --num_envs 4 --seed 1 \
        --device cuda --enable_cameras --out outputs/diagnose/cs_seed1_x4.jsonl
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", type=str, default="HCIS-ToyBlocksColorSorting-SingleArm-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_episodes", type=int, default=16, help="Episodes over all envs (rounded up to whole rounds).")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--lift_threshold", type=float, default=0.05, help="Lift (m) above the start height that counts as grasped.")
parser.add_argument("--sm_const", action="append", default=[], metavar="NAME=VALUE")
parser.add_argument("--snapshot_dir", type=str, default=None,
                    help="Save the wrist and front images at the end of every block's grasp and release phases of round 0.")
parser.add_argument("--out", type=str, default=None, help="JSONL output (default: outputs/diagnose/cs_<timestamp>.jsonl).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import simulator.tasks  # noqa: E402,F401

if args_cli.task.endswith(".py"):  # an evaluation file (eval/*.py), as in rollout.py
    import importlib.util

    _spec = importlib.util.spec_from_file_location("eval_config", os.path.abspath(args_cli.task))
    _module = importlib.util.module_from_spec(_spec)
    __import__("sys").modules["eval_config"] = _module
    _spec.loader.exec_module(_module)
    args_cli.task = _module.TASK_ID
from simulator.datagen.state_machine import toy_blocks_color_matching, toy_blocks_color_sorting  # noqa: E402
from simulator.datagen.state_machine.overrides import apply_constant_overrides  # noqa: E402
from simulator.tasks.toy_blocks_color_sorting.sorting import BIN_NAMES, BLOCK_NAMES  # noqa: E402

if "ColorMatching" in args_cli.task:
    sm_module, SM_CLASS = toy_blocks_color_matching, toy_blocks_color_matching.ToyBlocksColorMatchingStateMachine
else:
    sm_module, SM_CLASS = toy_blocks_color_sorting, toy_blocks_color_sorting.ToyBlocksColorSortingStateMachine


def bin_of(env, name: str) -> torch.Tensor:
    """(num_envs,) long: index of the bin (BIN_NAMES) the block lies in, -1 for none."""
    pos = env.scene[name].data.root_pos_w
    result = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    for i, b in enumerate(BIN_NAMES):
        off = pos - env.scene[b].data.root_pos_w  # bins are not rotated
        ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for axis, (low, high) in enumerate(SM_CLASS.BIN_INSIDE):
            ok &= (off[:, axis] > low) & (off[:, axis] < high)
        result[ok] = i
    return result


def tilt_deg(env, name: str) -> torch.Tensor:
    """(num_envs,) angle (deg) between the block's local z axis and world z (0 = as it started, upright)."""
    from isaaclab.utils.math import quat_apply

    q = env.scene[name].data.root_quat_w
    z = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(q.shape[0], 3))
    return torch.rad2deg(torch.acos(z[:, 2].clamp(-1.0, 1.0)))


def save_snapshot(obs, rnd: int, block: str, phase: str) -> None:
    from PIL import Image

    for e in range(obs["front"].shape[0]):
        row = np.concatenate([obs["front"][e].cpu().numpy(), obs["wrist"][e].cpu().numpy()], axis=1).astype(np.uint8)
        Image.fromarray(row).save(os.path.join(args_cli.snapshot_dir, f"r{rnd}_e{e}_{block}_{phase}.jpg"), quality=85)


@torch.inference_mode()
def run_round(env, sm, rnd: int):
    env.reset()
    sm.reset()
    origins = env.scene.env_origins
    start = {n: (env.scene[n].data.root_pos_w - origins).clone() for n in BLOCK_NAMES}
    max_z = {n: start[n][:, 2].clone() for n in BLOCK_NAMES}
    nan3 = lambda: torch.full((env.num_envs, 3), float("nan"), device=env.device)  # noqa: E731
    nan1 = lambda: torch.full((env.num_envs,), float("nan"), device=env.device)  # noqa: E731
    detail = {n: {"hand_minus_obj_pre_close": nan3(), "hand_minus_obj_grasp": nan3(),
                  "width_grasp": nan1(), "width_lift": nan1(), "bin_at_release": nan1(),
                  # at the last step of lower (just before the gripper opens), relative to the target bin's floor center
                  "hand_minus_bin_lower": nan3(), "hand_minus_bin_move": nan3(), "obj_minus_bin_lower": nan3(), "tilt_deg_lower": nan1(),
                  "tilt_deg_lift": nan1(), "arm_joints_lower": torch.full((env.num_envs, 7), float("nan"), device=env.device),
                  "yaw_jitter": nan1()} for n in BLOCK_NAMES}
    robot = env.scene["robot"]
    arm_ids = [list(robot.data.joint_names).index(f"panda_joint{i}") for i in range(1, 8)]
    finger_ids = [list(robot.data.joint_names).index(j) for j in ("panda_finger_joint1", "panda_finger_joint2")]
    still = {n: {} for n in BLOCK_NAMES}  # phase -> steps at its end in which no hand moved more than 0.3 mm
    prev_hand = None
    obs = None
    while not sm.is_episode_done and simulation_app.is_running():
        phase = sm.phase_name
        block = BLOCK_NAMES[min(sm._current_object_idx, len(BLOCK_NAMES) - 1)]
        last_step_of_phase = sm.step_count == sm._events_dt[sm._event] - 1
        sm.pre_step(env)
        obs, *_ = env.step(sm.get_action(env))
        hand = robot.data.body_pos_w[:, sm._ee_body_idx]
        rel = hand - env.scene[block].data.root_pos_w
        moved = prev_hand is None or bool(((hand - prev_hand).norm(dim=-1) > 3e-4).any())
        still[block][phase] = 0 if moved else still[block].get(phase, 0) + 1
        prev_hand = hand.clone()
        width = robot.data.joint_pos[:, finger_ids].sum(dim=-1)
        if phase == "descend":
            detail[block]["hand_minus_obj_pre_close"] = rel.clone()
        elif phase == "grasp":
            detail[block]["hand_minus_obj_grasp"] = rel.clone()
            detail[block]["width_grasp"] = width.clone()
        elif phase == "lift":
            detail[block]["width_lift"] = width.clone()
            detail[block]["tilt_deg_lift"] = tilt_deg(env, block)
        elif phase == "move_above_bin":
            detail[block]["hand_minus_bin_move"] = (hand - sm.target_bin_pos_w(env, sm._current_object_idx)).clone()
        elif phase == "lower":
            bin_pos = sm.target_bin_pos_w(env, sm._current_object_idx)
            detail[block]["hand_minus_bin_lower"] = (hand - bin_pos).clone()
            detail[block]["obj_minus_bin_lower"] = (env.scene[block].data.root_pos_w - bin_pos).clone()
            detail[block]["tilt_deg_lower"] = tilt_deg(env, block)
            detail[block]["arm_joints_lower"] = robot.data.joint_pos[:, arm_ids].clone()
        if sm._gripper_down_yaw_offset_w is not None:
            detail[block]["yaw_jitter"] = sm._gripper_down_yaw_offset_w.clone()
        elif phase == "release":
            detail[block]["bin_at_release"] = bin_of(env, block).float()
        if args_cli.snapshot_dir and rnd == 0 and last_step_of_phase and phase in ("grasp", "lower"):
            save_snapshot(obs["policy"], rnd, block, phase)
        sm.advance()
        for n in BLOCK_NAMES:
            max_z[n] = torch.maximum(max_z[n], env.scene[n].data.root_pos_w[:, 2] - origins[:, 2])
    print("[diagnose] still steps at phase ends:", still, flush=True)
    # let the last block settle
    final_bins = {n: bin_of(env, n) for n in BLOCK_NAMES}
    end = {n: (env.scene[n].data.root_pos_w - origins).clone() for n in BLOCK_NAMES}
    return start, max_z, final_bins, end, detail


def main():
    overrides = apply_constant_overrides(sm_module, args_cli.sm_const)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    env_cfg.terminations.time_out = None
    env_cfg.terminations.success = None
    env_cfg.recorders = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    if args_cli.snapshot_dir:
        os.makedirs(args_cli.snapshot_dir, exist_ok=True)

    out_path = args_cli.out or os.path.join("outputs", "diagnose", time.strftime("cs_%Y%m%d_%H%M%S") + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out = open(out_path, "w", encoding="utf-8")
    robot = env.scene["robot"]
    arm_ids = [list(robot.data.joint_names).index(f"panda_joint{i}") for i in range(1, 8)]
    limits = robot.data.soft_joint_pos_limits[0, arm_ids].tolist()
    out.write(json.dumps({"type": "header", "task": args_cli.task, "seed": args_cli.seed, "num_envs": args_cli.num_envs,
                          "arm_soft_limits": [[round(a, 3), round(b, 3)] for a, b in limits],
                          "overrides": {k: repr(v) for k, v in overrides.items()}}) + "\n")

    sm = SM_CLASS()
    sm.setup(env)
    rounds = -(-args_cli.num_episodes // env.num_envs)
    records = []
    for rnd in range(rounds):
        t0 = time.time()
        start, max_z, final_bins, end, detail = run_round(env, sm, rnd)
        for e in range(env.num_envs):
            rec = {"type": "episode", "episode": rnd * env.num_envs + e, "env": e,
                   "block_colors": env.sorting_block_colors[e], "bin_colors": env.sorting_bin_colors[e],
                   "wall_s": round(time.time() - t0, 1), "blocks": {}}
            for b, n in enumerate(BLOCK_NAMES):
                target = int(env.sorting_target_bin[e, b])
                final = int(final_bins[n][e])
                lift = float(max_z[n][e] - start[n][e, 2])
                lifted = lift > args_cli.lift_threshold
                outcome = "ok" if final == target else ("wrong_bin" if final >= 0 else ("dropped" if lifted else "missed"))
                obj = {"start_xyz": [round(float(v), 4) for v in start[n][e]],
                       "end_xyz": [round(float(v), 4) for v in end[n][e]],
                       "target_bin": BIN_NAMES[target], "final_bin": BIN_NAMES[final] if final >= 0 else None,
                       "lift_m": round(lift, 3), "lifted": lifted, "outcome": outcome}
                for key, val in detail[n].items():
                    v = val[e]
                    obj[key] = [round(float(x), 4) for x in v] if v.dim() else round(float(v), 4)
                rec["blocks"][n] = obj
            rec["success"] = all(o["outcome"] == "ok" for o in rec["blocks"].values())
            records.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            status = "success" if rec["success"] else "FAIL " + ",".join(
                f"{n}({o['outcome']})" for n, o in rec["blocks"].items() if o["outcome"] != "ok")
            print(f"[diagnose] episode {rec['episode']}: {status}  ({rec['wall_s']} s)", flush=True)

    n = len(records)
    print(f"\n[diagnose] success {sum(r['success'] for r in records)}/{n}  overrides={overrides}", flush=True)
    for name in BLOCK_NAMES:
        counts = {k: sum(r["blocks"][name]["outcome"] == k for r in records) for k in ("missed", "dropped", "wrong_bin")}
        print(f"[diagnose] {name:10s} " + "  ".join(f"{k} {v:3d}" for k, v in counts.items()), flush=True)
    print(f"[diagnose] log: {out_path}", flush=True)
    out.close()
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
