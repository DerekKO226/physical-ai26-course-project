import gymnasium as gym


gym.register(
    id="HCIS-ToyBlocksColorSorting-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_sorting_env_cfg:ToyBlocksColorSortingEnvCfg",
    },
)

gym.register(
    id="HCIS-ToyBlocksColorSorting-Paired-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_sorting_env_cfg:ToyBlocksColorSortingPairedEnvCfg",
    },
)
