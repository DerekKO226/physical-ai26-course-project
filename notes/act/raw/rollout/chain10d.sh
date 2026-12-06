#!/bin/bash
# Chain 10d (2026-12-06): after chain10c: is the round-2 start image stale with rerender 0, and fresh with rerender 3?
# (rerender 2/3/5 did not change the round-0 step-0 check, which may be special: first frames after scene creation)
P=$1
echo "$(date -u +%T) waiting for chain10c (pid $P)"
while kill -0 $P 2>/dev/null; do sleep 5; done
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[render_check\]\|num_rerenders\|Final success\|Traceback\|Error" /c/pai/$1.log | head -20
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --step_hz 0 --eval_rounds=8 --render_check_round_start"
sim rcr_rr0 "$BASE"
sim rcr_rr3 "$BASE --rerender_on_reset 3"
echo "$(date -u +%T) all done"
