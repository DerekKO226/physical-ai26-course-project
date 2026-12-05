#!/bin/bash
# Overnight chain (2026-12-04 night): wait for act_v0 rollout, then three act_v1 rollouts (50 rounds, seed 42, num_envs 1).
cd /c/pai
until grep -q "per-episode log written" rollout_v0.log; do sleep 30; done
sleep 90   # let Isaac Sim close
run() {  # name, extra args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=50 --seed 42 $2" > /c/pai/rollout_$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$? $(grep -a 'Final success' /c/pai/rollout_$1.log)"
  sleep 60
}
run v1       "--policy_checkpoint_path=outputs/train/act_v1/pretrained_model"
run v1_te    "--policy_checkpoint_path=outputs/train/act_v1_te/pretrained_model"
run v1_nas50 "--policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50"
echo "$(date -u +%T) all done"
