@echo off
call C:\pai\sim.cmd scripts\datagen\diagnose_state_machine.py --num_episodes 32 --num_envs 4 --seed 1 --step_hz 0 --device cuda --enable_cameras --out outputs/diagnose/yawpi2_seed1_x4.jsonl --sm_const "_GRASP_YAW_OFFSET_PER_OBJECT={'green_block': 1.5707963267948966, 'blue_block': 1.5707963267948966, 'red_block': 0.0}"
