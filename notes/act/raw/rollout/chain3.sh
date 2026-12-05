#!/bin/bash
# Chain 3 (2026-12-05): act_v1 inference settings, 50 episodes each, 4 parallel envs, progress-instrumented rollout (commit 28b2cca).
cd /c/pai
run() {  # name, checkpoint, extra args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --eval_rounds=50 --seed 42 --policy_checkpoint_path=outputs/train/$2/pretrained_model $3" > /c/pai/rollout_$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$? $(grep -a 'Final success' /c/pai/rollout_$1.log)"
  if grep -a -q Traceback /c/pai/rollout_$1.log; then echo "Traceback in $1, stopping"; exit 1; fi
  sleep 60
}
run x4_v1_nas50 act_v1    "--policy_action_horizon=50"
run x4_v1_te    act_v1_te ""
run x4_v1_nas25 act_v1    "--policy_action_horizon=25"
run x4_v1       act_v1    ""
echo "$(date -u +%T) all done"
