#!/bin/bash
# Chain 32 (2026-12-10): episode videos for the group meeting. act_v6 te and act_v4 te, seed 42, 8 eps each
# (act_v4 te failed eps 4 and 5 in both 50-eps runs), rerender 5 (default).
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1 < /dev/null)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|episode videos\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=8"
sim video_v6_te "$BASE --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model --video_dir=outputs/video/act_v6_te_s42"
sim video_v4_te "$BASE --policy_checkpoint_path=outputs/train/act_v4_te/pretrained_model --video_dir=outputs/video/act_v4_te_s42"
echo "$(date -u +%T) all done"
