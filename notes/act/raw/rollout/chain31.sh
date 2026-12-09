#!/bin/bash
# Chain 31 (2026-12-09): act_v6 te under the course fix (num_rerenders_on_reset = 5, upstream 99327bf),
# eval seeds 42 and 0, 50 eps each (experiment_log 10.23). Earlier act_v6 te runs used rerender 0: 50/50 each.
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1 < /dev/null)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model"
for s in 42 0; do sim act_v6_te_rr5_s$s "$BASE --seed $s"; done
echo "$(date -u +%T) all done"
