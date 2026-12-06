#!/bin/bash
# Chain 10c (2026-12-06): after chain10b: on-demand N sweep (D with N=3 dropped act_v1 to 12/50). Does a larger N bring
# the inference images close to every-step rendering (diff after 1 extra render ~0.2-0.3)?
P=$1
echo "$(date -u +%T) waiting for chain10b (pid $P)"
while kill -0 $P 2>/dev/null; do sleep 5; done
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[profile\] [0-9]\|\[render_check\]\|Traceback\|Error" /c/pai/$1.log | head -40
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --step_hz 0 --eval_rounds=1 --render_check 12 --profile_steps 300"
for n in 6 10 16; do sim rc_od$n "$BASE --render_on_demand $n"; done
echo "$(date -u +%T) all done"
