@echo off
call C:\pai\sim.cmd scripts\datagen\generate.py --task HCIS-ToyBlocksColorSorting-Paired-SingleArm-v0 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --num_demos 300 --lerobot_dataset_repo_id local/sorting_paired_v1 --seed 7
