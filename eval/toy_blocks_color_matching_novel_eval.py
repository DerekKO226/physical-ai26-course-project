"""New colors evaluation of Toy Blocks Color Matching (group proposal, section 6): the color out-of-distribution test: three blocks of three colors no demonstration has
(orange, cyan, pink, brown, white).

The boxes always have three different colors. Positions and light as in the demonstrations. The colors of episode i are
fixed by the seed (``matching.color_case``). Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_matching.matching import NOVEL_COLOR_SETS
from simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import ToyBlocksColorMatchingEnvCfg


@configclass
class ToyBlocksColorMatchingNovelEvalEnvCfg(ToyBlocksColorMatchingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(NOVEL_COLOR_SETS)
    color_mode: str = "distinct"


TASK_ID = "Advanced-ToyBlocksColorMatching-Novel-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorMatchingNovelEvalEnvCfg"},
)
