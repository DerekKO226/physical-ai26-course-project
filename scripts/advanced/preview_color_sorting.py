"""Save camera images of the Toy Blocks Color Sorting scene, to check the layout and the colors by eye.

For every reset (round), each env is rendered under the light settings of --lights (color temperature in K and
intensity), and the front and wrist images are written to --out_dir as one PNG per round and light:
``round<r>_<temperature>K_<intensity>.png`` with one row per env (front | wrist), labeled with the episode's colors.

Usage (Windows, simulator environment):
    python scripts/advanced/preview_color_sorting.py --num_envs 2 --rounds 3 --enable_cameras --out_dir outputs/preview
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", type=str, default="HCIS-ToyBlocksColorSorting-SingleArm-v0")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--settle_steps", type=int, default=30, help="Steps after reset before the first image.")
parser.add_argument("--lights", type=str, default="3000:2500,3000:8000,6500:2500,6500:8000",
                    help="Comma-separated <temperature K>:<intensity> light settings to render.")
parser.add_argument("--out_dir", type=str, default="outputs/preview_color_sorting")
parser.add_argument("--npz", type=str, default=None, help="Instead of PNGs: save the front images (N, H, W, 3), each"
                    " episode's true bins (N, 3) and colors under the episode's own light, to test a matcher offline.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import simulator.tasks  # noqa: E402,F401

if args_cli.task.endswith(".py"):  # an evaluation file (eval/*.py), as in rollout.py
    import importlib.util

    _spec = importlib.util.spec_from_file_location("eval_config", os.path.abspath(args_cli.task))
    _module = importlib.util.module_from_spec(_spec)
    __import__("sys").modules["eval_config"] = _module
    _spec.loader.exec_module(_module)
    args_cli.task = _module.TASK_ID
from simulator.utils.scene_factors import env_prims  # noqa: E402


def hold_action(env) -> torch.Tensor:
    """Joint targets that hold the arm at its home pose, gripper open."""
    robot = env.scene["robot"]
    ids = [list(robot.data.joint_names).index(f"panda_joint{i}") for i in range(1, 8)]
    action = torch.zeros(env.num_envs, 8, device=env.device)
    action[:, :7] = robot.data.default_joint_pos[:, ids]
    action[:, 7] = 1.0
    return action


def set_light(env, temperature: float, intensity: float) -> None:
    for prim in env_prims(env.scene, "rect_light", range(env.num_envs)):
        prim.GetAttribute("inputs:enableColorTemperature").Set(True)
        prim.GetAttribute("inputs:colorTemperature").Set(float(temperature))
        prim.GetAttribute("inputs:intensity").Set(float(intensity))


def grab(env, steps: int = 6) -> dict:
    obs = None
    for _ in range(steps):  # cameras refresh every 2 steps; give the renderer a few frames
        obs, *_ = env.step(hold_action(env))
    return obs["policy"]


def label(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    draw.text((6, 5), text, fill=(255, 255, 255))
    return im


def sheet(policy_obs, texts: list[str]) -> Image.Image:
    rows = []
    for e, text in enumerate(texts):
        front = policy_obs["front"][e].cpu().numpy().astype(np.uint8)
        wrist = policy_obs["wrist"][e].cpu().numpy().astype(np.uint8)
        row = np.concatenate([np.asarray(label(front, text)), np.asarray(label(wrist, "wrist"))], axis=1)
        rows.append(row)
    return Image.fromarray(np.concatenate(rows, axis=0))


def main() -> None:
    os.makedirs(args_cli.out_dir, exist_ok=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    lights = [tuple(float(v) for v in item.split(":")) for item in args_cli.lights.split(",")]

    store = {"front": [], "target": [], "blocks": [], "bins": []}
    for r in range(args_cli.rounds):
        env.reset()
        for _ in range(args_cli.settle_steps):
            obs, *_ = env.step(hold_action(env))
        if args_cli.npz:
            store["front"].append(obs["policy"]["front"].cpu().numpy().astype(np.uint8))
            store["target"].append(env.sorting_target_bin.cpu().numpy())
            store["blocks"] += [list(c.values()) for c in env.sorting_block_colors]
            store["bins"] += [list(c.values()) for c in env.sorting_bin_colors]
            continue
        texts = []
        for e in range(env.num_envs):
            blocks = env.sorting_block_colors[e]
            bins = env.sorting_bin_colors[e]
            texts.append("blocks " + " ".join(f"{k}={v}" for k, v in blocks.items())
                         + " | bins " + " ".join(f"{k[-1]}={v}" for k, v in bins.items()))
            print(f"round {r} env {e}: {texts[-1]}")
            print(f"  task text: {env.cfg.task_text(env, e)}")
            for name in ("bridge", "cylinder", "triangle"):
                pos = (env.scene[name].data.root_pos_w[e] - env.scene.env_origins[e]).tolist()
                print(f"  {name} pos {[round(v, 3) for v in pos]}")
        for temperature, intensity in lights:
            set_light(env, temperature, intensity)
            policy_obs = grab(env)
            path = os.path.join(args_cli.out_dir, f"round{r}_{int(temperature)}K_{int(intensity)}.png")
            sheet(policy_obs, texts).save(path)
            print("wrote", path)
    if args_cli.npz:
        os.makedirs(os.path.dirname(args_cli.npz) or ".", exist_ok=True)
        np.savez_compressed(args_cli.npz, front=np.concatenate(store["front"]), target=np.concatenate(store["target"]),
                            blocks=np.array(store["blocks"]), bins=np.array(store["bins"]))
        print("wrote", args_cli.npz)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
