#!/bin/bash
# 12-14: evaluate act_csp_v1 300k (P1) and act_cst_v1 300k (P2, --state_sorting_target): te k 0.01, rerender 5,
# seed 42, 4 env, 50 eps each, seen then held-out color sets.
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
for m in csp cst; do
  n=act_${m}_v1_300k_te
  rm -rf $W/outputs/train/$n; mkdir -p $W/outputs/train/$n
  rsync -a outputs/train/act_${m}_v1/checkpoints/300000/pretrained_model $W/outputs/train/$n/ || { echo "rsync failed"; exit 1; }
  python3 - $W/outputs/train/$n/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4); print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"], c["input_features"]["observation.state"]["shape"])
PY
done
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50"
for m in csp cst; do
  [ $m = cst ] && X="--state_sorting_target" || X=""
  for t in seen heldout; do
    [ $t = seen ] && f=eval/toy_blocks_color_sorting_eval.py || f=eval/toy_blocks_color_sorting_heldout_eval.py
    sim ${m}_v1_300k_te_${t}_s42 "$B $X --task=$f --policy_checkpoint_path=outputs/train/act_${m}_v1_300k_te/pretrained_model"
  done
done
echo "$(date '+%F %T') all done"
