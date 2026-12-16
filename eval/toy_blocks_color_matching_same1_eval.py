"""Same color, 1 color evaluation of Toy Blocks Color Matching (group proposal, section 6): all three blocks have one training color and belong in one box; no demonstration has this.

The boxes always have three different colors. Positions and light as in the demonstrations. The colors of episode i are
fixed by the seed (``matching.color_case``). Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_matching.matching import TRAIN_COLOR_SETS
from simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import ToyBlocksColorMatchingEnvCfg


@configclass
class ToyBlocksColorMatchingSame1EvalEnvCfg(ToyBlocksColorMatchingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    color_mode: str = "one_same"


TASK_ID = "Advanced-ToyBlocksColorMatching-Same1-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorMatchingSame1EvalEnvCfg"},
)
