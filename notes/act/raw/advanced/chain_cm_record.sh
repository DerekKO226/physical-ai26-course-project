#!/bin/bash
# wait for diag2 (16 episodes of the state machine); >= 15 successes -> record 180 demonstrations (seed 11, 4 env)
while pgrep -f "^/bin/bash /c/pai/adv/diag2.sh" >/dev/null; do sleep 3; done
ok=$(grep -a 'diagnose\] success' /c/pai/adv/diag_cm2.log | sed 's/.*success \([0-9]*\)\/.*/\1/')
echo "$(date '+%F %T') diag success $ok/16"
[ "${ok:-0}" -ge 15 ] || { echo "diag not good enough, stop"; exit 1; }
echo "$(date '+%F %T') start recording"
/c/pai/adv/sim.sh gen_cm_v1 'scripts\datagen\generate.py --task HCIS-ToyBlocksColorMatching-SingleArm-v0 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --num_demos 180 --lerobot_dataset_repo_id local/matching_v1 --seed 11 --step_hz 1000'
echo "$(date '+%F %T') recording finished"
