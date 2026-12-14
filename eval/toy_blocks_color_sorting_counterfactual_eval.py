"""Counterfactual evaluation of Toy Blocks Color Sorting (advanced level): does the policy follow the bin colors?

Same as the seen-colors evaluation (16 training color sets, blocks within +-3 cm, same lighting range), but three
consecutive counted episodes share one scene (block positions, light, block colors) and differ only in the bin
colors, rotated by one bin per episode: each block's answer is each of the three bins once while everything else
stays put. A policy that reads the colors moves each block's destination with its bin; one that goes by position
keeps it. Run a multiple of 3 episodes (e.g. --eval_rounds=60 for 20 scenes); episodes 3s, 3s+1, 3s+2 are scene s.
Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_sorting.sorting import TRAIN_COLOR_SETS
from simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg import ToyBlocksColorSortingEnvCfg


@configclass
class ToyBlocksColorSortingCounterfactualEvalEnvCfg(ToyBlocksColorSortingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    block_xy_range: float = 0.03
    rollout_scene_repeats: int = 3


TASK_ID = "Advanced-ToyBlocksColorSorting-Counterfactual-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorSortingCounterfactualEvalEnvCfg"},
)
