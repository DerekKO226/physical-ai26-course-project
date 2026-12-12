#!/bin/bash
# act_cs_v1 evaluation (2026-12-12): te k 0.01, rerender 5 (default), seed 42, 50 eps each:
# 300k seen / held-out, then 200k seen / held-out.
sim() {
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50"
for ck in 300k 200k; do
  for t in seen heldout; do
    [ $t = seen ] && f=eval/toy_blocks_color_sorting_eval.py || f=eval/toy_blocks_color_sorting_heldout_eval.py
    sim cs_v1_${ck}_te_${t}_s42 "$B --task=$f --policy_checkpoint_path=outputs/train/act_cs_v1_${ck}_te/pretrained_model"
  done
done
echo "$(date '+%F %T') all done"
