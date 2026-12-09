#!/bin/bash
# Chain 30 (2026-12-09): generalization over eval seeds. act_v6 te (seed 42: 100/100) and act_v4 te (82/100)
# on new eval seeds 0 / 123 / 2026, 50 eps each (experiment_log 10.21).
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1 < /dev/null)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "Final success\|per-episode log:\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --eval_rounds=50"
for s in 0 123 2026; do sim act_v6_te_s$s "$BASE --seed $s --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model"; done
for s in 0 123 2026; do sim act_v4_te_s$s "$BASE --seed $s --policy_checkpoint_path=outputs/train/act_v4_te/pretrained_model"; done
echo "$(date -u +%T) all done"
