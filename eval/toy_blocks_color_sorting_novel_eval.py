"""New-color evaluation of Toy Blocks Color Sorting (advanced level): colors no demonstration has.

Blocks and bins take three of orange, pink, brown and white (sorting.NOVEL_PALETTE; 4 color sets), the proposal's
out-of-distribution color test. Everything else as the seen-colors evaluation (blocks within +-3 cm, same lighting
range, 60 s). Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_sorting.sorting import NOVEL_COLOR_SETS
from simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg import ToyBlocksColorSortingEnvCfg


@configclass
class ToyBlocksColorSortingNovelEvalEnvCfg(ToyBlocksColorSortingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(NOVEL_COLOR_SETS)
    block_xy_range: float = 0.03


TASK_ID = "Advanced-ToyBlocksColorSorting-NovelColors-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorSortingNovelEvalEnvCfg"},
)
