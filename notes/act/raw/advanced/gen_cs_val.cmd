@echo off
call C:\pai\sim.cmd scripts\datagen\generate.py --task HCIS-ToyBlocksColorSorting-SingleArm-v0 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --num_demos 40 --lerobot_dataset_repo_id local/sorting_val --seed 5
