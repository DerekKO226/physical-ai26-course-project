#!/bin/bash
# act_cs_v1: resume 300k -> 600k (user 12-12), then evaluate 600k / 500k / 400k on seen color sets
# (te k 0.01, rerender 5, seed 42, 50 eps each).
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
echo "$(date '+%F %T') start resume act_cs_v1 300k -> 600k"
uv run lerobot-train --config_path=outputs/train/act_cs_v1/checkpoints/300000/pretrained_model/train_config.json --resume=true --steps=600000 > outputs/train_act_cs_v1_resume600k.log 2>&1
echo "$(date '+%F %T') end train exit=$?"
ls outputs/train/act_cs_v1/checkpoints/
[ -d outputs/train/act_cs_v1/checkpoints/600000 ] || { echo "no 600000 checkpoint, stop"; exit 1; }
sim() {
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py"
for ck in 600 500 400; do
  n=act_cs_v1_${ck}k_te
  rm -rf $W/outputs/train/$n; mkdir -p $W/outputs/train/$n
  rsync -a outputs/train/act_cs_v1/checkpoints/${ck}000/pretrained_model $W/outputs/train/$n/ || { echo "rsync $ck failed"; exit 1; }
  python3 - $W/outputs/train/$n/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4); print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
  sim cs_v1_${ck}k_te_seen_s42 "$B --policy_checkpoint_path=outputs/train/$n/pretrained_model"
done
echo "$(date '+%F %T') all done"
