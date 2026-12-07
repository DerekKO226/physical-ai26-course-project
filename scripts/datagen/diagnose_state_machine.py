"""Measure the toy-blocks state machine's success rate and where it fails (no recording).

Runs --num_episodes episodes of the scripted state machine and writes one JSON line per
episode to --out: the start position of every block, how high each block was lifted, and
whether each block ended inside the storage box. The summary separates the two failure
modes per block:

- missed:  the block was never lifted (grasp missed or slipped right away);
- dropped: the block was lifted but did not end in the box (lost during transport or placing).

State machine constants can be overridden for A/B runs without editing the file, e.g.
    --sm_const _GRIPPER_DOWN_YAW_OFFSET_RANGE="(0.0, 0.0)" --sm_const _PHASE_DURATIONS_PER_OBJECT="(250, 100, 60, 100, 250, 50, 30)"
Keep --seed and --num_envs fixed when comparing runs: together they fix the episode sequence.

Usage:
    python scripts/datagen/diagnose_state_machine.py --num_episodes 30 --seed 1 \
        --device cuda --enable_cameras --step_hz 0
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Diagnose the toy-blocks state machine.")
parser.add_argument("--task", type=str, default="HCIS-ToyBlocksCollection-SingleArm-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--num_episodes", type=int, default=20, help="Episodes over all envs (rounded up to whole rounds).")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--step_hz", type=int, default=0, help="Stepping rate limit in Hz; 0 runs as fast as possible.")
parser.add_argument("--lift_threshold", type=float, default=0.05, help="Lift (m) above the start height that counts as grasped.")
parser.add_argument("--sm_const", action="append", default=[], metavar="NAME=VALUE",
                    help="Override a module constant of the state machine (Python literal). Repeatable.")
parser.add_argument("--out", type=str, default=None, help="JSONL output (default: outputs/diagnose/<timestamp>.jsonl).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from simulator.datagen.state_machine import toy_blocks_collection as sm_module  # noqa: E402
from simulator.datagen.state_machine.overrides import apply_constant_overrides  # noqa: E402

OBJECTS = sm_module._OBJECT_NAMES
BOX = sm_module._STORAGE_BOX_NAME
_STATIC_STEP_M = 0.0005  # hand displacement per step (m) below which it counts as standing still


def in_box(env, name: str) -> torch.Tensor:
    """(num_envs,) bool: the block is inside the state machine's success ranges around the box."""
    box = env.scene[BOX].data.root_pos_w
    off = env.scene[name].data.root_pos_w - box
    ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for axis, (low, high) in enumerate((sm_module._SUCCESS_X_RANGE, sm_module._SUCCESS_Y_RANGE, sm_module._SUCCESS_Z_RANGE)):
        ok &= (off[:, axis] > low) & (off[:, axis] < high)
    return ok


@torch.inference_mode()  # as generate.py: reset and steps all run in inference mode
def run_round(env, sm, period: float):
    """Run one episode in every env; return start positions, max heights, fell flags, and final in-box flags."""
    env.reset()
    sm.reset()
    origins = env.scene.env_origins
    start = {n: (env.scene[n].data.root_pos_w - origins).clone() for n in OBJECTS}
    max_z = {n: start[n][:, 2].clone() for n in OBJECTS}
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    # Random grasp-yaw jitter (rad) the state machine drew for each block, captured while that block is handled.
    yaw_jitter = {n: torch.full((env.num_envs,), float("nan"), device=env.device) for n in OBJECTS}
    # Grasp details per block, each the value at the last step of its phase:
    # hand (panda_hand) minus block position at the end of the approach that stops above the block (pre-grasp
    # alignment only, else NaN) and at the end of the pre-grasp align phase (NaN when the plan has none),
    # just before the gripper closes (end of approach, or of descend with pre-grasp alignment) and at the end of grasp,
    # finger width (sum of both finger joints, m) at the end of grasp and of lift. A width near 0 means the fingers closed on nothing.
    # static_steps_pre_close: steps the hand stood still (moved < _STATIC_STEP_M per step) right before the gripper
    # closed, i.e. a hold a policy sees as an unchanging observation; max_static_steps_pre_grasp: the longest such run
    # anywhere in approach / align / descend; max_static_steps_<phase>: the longest still run seen during that phase
    # (a run that started in an earlier phase counts in full).
    nan3 = lambda: torch.full((env.num_envs, 3), float("nan"), device=env.device)  # noqa: E731
    nan1 = lambda: torch.full((env.num_envs,), float("nan"), device=env.device)  # noqa: E731
    # The approach-target xy offset the state machine drew for each block (v3b perturbation; NaN when off).
    detail = {n: {"hand_minus_obj_pre_align": nan3(), "hand_minus_obj_align": nan3(),
                  "hand_minus_obj_approach": nan3(), "hand_minus_obj_grasp": nan3(),
                  "width_grasp": nan1(), "width_lift": nan1(),
                  "static_steps_pre_close": nan1(), "max_static_steps_pre_grasp": nan1(),
                  **{f"max_static_steps_{ph}": nan1() for ph in ("approach", "align", "descend")},
                  "perturb_xy": torch.full((env.num_envs, 2), float("nan"), device=env.device)} for n in OBJECTS}
    robot = env.scene["robot"]
    finger_ids = [list(robot.data.joint_names).index(j) for j in ("panda_finger_joint1", "panda_finger_joint2")]
    prev_hand = robot.data.body_pos_w[:, sm._ee_body_idx].clone()
    static_run = torch.zeros(env.num_envs, device=env.device)
    max_static = torch.zeros(env.num_envs, device=env.device)
    while not sm.is_episode_done and simulation_app.is_running():
        tick = time.time()
        phase = sm.phase_name  # the phase this step's action belongs to
        sm.pre_step(env)
        env.step(sm.get_action(env))
        obj = OBJECTS[min(sm._current_object_idx, len(OBJECTS) - 1)]
        if sm._gripper_down_yaw_offset_w is not None:
            yaw_jitter[obj] = sm._gripper_down_yaw_offset_w.clone()
        hand = robot.data.body_pos_w[:, sm._ee_body_idx]
        hand_rel = hand - env.scene[obj].data.root_pos_w
        if phase in ("approach", "align", "descend"):
            still = torch.linalg.norm(hand - prev_hand, dim=-1) < _STATIC_STEP_M
            static_run = torch.where(still, static_run + 1, torch.zeros_like(static_run))
            max_static = torch.maximum(max_static, static_run)
            detail[obj]["static_steps_pre_close"] = static_run.clone()
            detail[obj]["max_static_steps_pre_grasp"] = max_static.clone()
            key = f"max_static_steps_{phase}"
            detail[obj][key] = torch.fmax(detail[obj][key], static_run)
        else:
            static_run.zero_()
            max_static.zero_()
        prev_hand = hand.clone()
        width = robot.data.joint_pos[:, finger_ids].sum(dim=-1)
        if sm._pregrasp_perturb_xy_w is not None:
            detail[obj]["perturb_xy"] = sm._pregrasp_perturb_xy_w.clone()
        if phase == "approach" and sm._pregrasp_align:
            detail[obj]["hand_minus_obj_pre_align"] = hand_rel.clone()
        if phase == "align":
            detail[obj]["hand_minus_obj_align"] = hand_rel.clone()
        elif phase in ("approach", "descend"):
            detail[obj]["hand_minus_obj_approach"] = hand_rel.clone()
        elif phase == "grasp":
            detail[obj]["hand_minus_obj_grasp"] = hand_rel.clone()
            detail[obj]["width_grasp"] = width.clone()
        elif phase == "lift":
            detail[obj]["width_lift"] = width.clone()
        sm.advance()
        for n in OBJECTS:
            z = env.scene[n].data.root_pos_w[:, 2] - origins[:, 2]
            max_z[n] = torch.maximum(max_z[n], z)
            fell |= env.scene[n].data.root_pos_w[:, 2] < 0.0
        if period:
            time.sleep(max(0.0, period - (time.time() - tick)))
    final = {n: in_box(env, n) for n in OBJECTS}
    return start, max_z, fell, final, yaw_jitter, detail


def main():
    overrides = apply_constant_overrides(sm_module, args_cli.sm_const)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device("keyboard")  # same action space as generate.py and rollout.py
    env_cfg.seed = args_cli.seed
    env_cfg.terminations.time_out = None
    env_cfg.terminations.success = None
    env_cfg.recorders = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    out_path = args_cli.out or os.path.join("outputs", "diagnose", time.strftime("%Y%m%d_%H%M%S") + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out = open(out_path, "w", encoding="utf-8")
    out.write(json.dumps({"type": "header", "task": args_cli.task, "seed": args_cli.seed,
                          "num_envs": args_cli.num_envs, "overrides": {k: repr(v) for k, v in overrides.items()}}) + "\n")

    sm = sm_module.ToyBlocksCollectionStateMachine()
    sm.setup(env)
    period = 1.0 / args_cli.step_hz if args_cli.step_hz > 0 else 0.0
    rounds = -(-args_cli.num_episodes // env.num_envs)
    records = []

    for rnd in range(rounds):
        t0 = time.time()
        start, max_z, fell, final, yaw_jitter, detail = run_round(env, sm, period)
        for e in range(env.num_envs):
            rec = {"type": "episode", "episode": rnd * env.num_envs + e, "env": e,
                   "success": all(bool(final[n][e]) for n in OBJECTS), "fell": bool(fell[e]),
                   "wall_s": round(time.time() - t0, 1), "objects": {}}
            for n in OBJECTS:
                lift = float(max_z[n][e] - start[n][e, 2])
                rec["objects"][n] = {"start_xyz": [round(float(v), 4) for v in start[n][e]],
                                     "yaw_jitter": round(float(yaw_jitter[n][e]), 4),
                                     "lift_m": round(lift, 3), "lifted": lift > args_cli.lift_threshold,
                                     "in_box": bool(final[n][e])}
                for key, val in detail[n].items():
                    v = val[e]
                    rec["objects"][n][key] = [round(float(x), 4) for x in v] if v.dim() else round(float(v), 4)
            records.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            status = "success" if rec["success"] else "FAIL " + ",".join(
                f"{n}({'dropped' if o['lifted'] else 'missed'})" for n, o in rec["objects"].items() if not o["in_box"])
            print(f"[diagnose] episode {rec['episode']}: {status}  ({rec['wall_s']} s)", flush=True)

    n = len(records)
    print(f"\n[diagnose] success {sum(r['success'] for r in records)}/{n}  overrides={overrides}", flush=True)
    for name in OBJECTS:
        missed = sum((not r["objects"][name]["in_box"]) and not r["objects"][name]["lifted"] for r in records)
        dropped = sum((not r["objects"][name]["in_box"]) and r["objects"][name]["lifted"] for r in records)
        print(f"[diagnose] {name:12s} missed {missed:3d}  dropped {dropped:3d}", flush=True)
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
