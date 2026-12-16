"""Same-color evaluation of Toy Blocks Color Sorting (advanced level): two of the three blocks share one color.

Colors of the 16 training sets; the bins have three distinct colors and one of them matches no block, so two blocks
belong in one bin (the proposal's "Same color: 2 colors" test). No demonstration has this: there every bin gets one
block. Everything else as the seen-colors evaluation. With --matcher_target add --matcher_per_block: the default
reading assigns one block per bin. Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_sorting.sorting import TRAIN_COLOR_SETS
from simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg import ToyBlocksColorSortingEnvCfg


@configclass
class ToyBlocksColorSortingSameColorEvalEnvCfg(ToyBlocksColorSortingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    block_xy_range: float = 0.03
    same_color_blocks: int = 2


TASK_ID = "Advanced-ToyBlocksColorSorting-SameColor-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorSortingSameColorEvalEnvCfg"},
)
