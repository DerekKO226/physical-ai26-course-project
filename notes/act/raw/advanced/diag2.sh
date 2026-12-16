#!/bin/bash
while kill -0 3713082 2>/dev/null; do sleep 3; done
/c/pai/adv/sim.sh diag_cm2 'scripts\advanced\diagnose_color_sorting.py --task HCIS-ToyBlocksColorMatching-SingleArm-v0 --num_episodes 16 --num_envs 4 --seed 2 --device cuda --enable_cameras --out outputs\diagnose\cm3.jsonl'
