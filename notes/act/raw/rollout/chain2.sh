#!/bin/bash
# Chain 2 (2026-12-05): n_action_steps sweep on act_v1, plus a 10-round repeat of nas50 to check run-to-run determinism.
cd /c/pai
run() {  # name, rounds, extra args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=$2 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model $3" > /c/pai/rollout_$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$? $(grep -a 'Final success' /c/pai/rollout_$1.log)"
  sleep 60
}
run v1_nas50_repeat10 10 "--policy_action_horizon=50"
run v1_nas25 50 "--policy_action_horizon=25"
run v1_nas10 50 "--policy_action_horizon=10"
echo "$(date -u +%T) all done"
