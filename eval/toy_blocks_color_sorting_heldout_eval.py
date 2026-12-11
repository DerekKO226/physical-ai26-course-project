"""Evaluation configuration of the Toy Blocks Color Sorting task (advanced level): the 4 color sets held out of the demonstrations (sorting.HELDOUT_COLOR_SETS).

As the Toy Blocks Collection evaluation: every block starts within +-3 cm of its nominal position (the
demonstrations use +-5 cm), lighting 2500-8000 at 3000-6500 K, 60 s per episode. Pass this file to rollout.py
as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_sorting.sorting import HELDOUT_COLOR_SETS
from simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg import ToyBlocksColorSortingEnvCfg


@configclass
class ToyBlocksColorSortingHeldoutEvalEnvCfg(ToyBlocksColorSortingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(HELDOUT_COLOR_SETS)
    block_xy_range: float = 0.03


TASK_ID = "Advanced-ToyBlocksColorSorting-HeldoutColors-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorSortingHeldoutEvalEnvCfg"},
)
