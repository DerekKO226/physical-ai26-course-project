#!/bin/bash
# 12-14 (user approved): after chain_eval_fixed.sh ends,
#  1. train act_csp_aux_v1 300k alone: sorting_paired_v1 + auxiliary target-bin loss (weight 1) + decision-frame
#     weighting (x3 on close + [30, 230)), scripts/advanced/train_act_aux.py; otherwise the same settings as act_csp_v1
#  2. rollout act_csp_aux_v1 300k seen, then held-out (te k 0.01, seed 42, 4 env, 50 eps)
#  3. resume act_csp_v1 300k -> 600k (control: does more training alone help), then rollout 600k seen
# A training run that crashes is resumed from its last checkpoint (up to 3 tries).
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
L=/c/pai/adv/chain_eval_fixed.log
until grep -q "all done" $L || ! pgrep -f "^/bin/bash /c/pai/adv/chain_eval_fixed.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') eval chain ended: $(tail -1 $L)"

train() {  # name steps log fresh-command resume-command
  local name=$1 steps=$2 log=$3 fresh=$4 resume=$5 out=outputs/train/$1
  for try in 1 2 3; do
    /c/pai/adv/gpu_wait.sh 8000
    if [ -d $out/checkpoints/last ]; then cmd=$resume
    elif [ -d $out/checkpoints ]; then echo "$out has checkpoints but no last, stop"; return 1
    else rm -rf $out; cmd=$fresh; fi  # only a failed fresh start without any checkpoint is removed
    echo "$(date '+%F %T') train $name try $try: $cmd"
    eval "$cmd" >> $log 2>&1
    rc=$?
    echo "$(date '+%F %T') train $name exit=$rc; checkpoints: $(ls $out/checkpoints 2>/dev/null | tr '\n' ' ')"
    [ -d $out/checkpoints/$(printf %06d $steps) ] && return 0
    sleep 60
  done
  return 1
}
to_windows() {  # source checkpoint dir, windows name
  rm -rf $W/outputs/train/$2; mkdir -p $W/outputs/train/$2
  rsync -a $1/pretrained_model $W/outputs/train/$2/ || return 1
  python3 - $W/outputs/train/$2/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4); print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
}
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50"
SEEN=eval/toy_blocks_color_sorting_eval.py
HELD=eval/toy_blocks_color_sorting_heldout_eval.py

AUX="uv run python scripts/advanced/train_act_aux.py --aux_weight 1 --key_weight 3 --key_window 30,230"
if train act_csp_aux_v1 300000 outputs/train_act_csp_aux_v1.log \
  "$AUX --dataset.repo_id=local/sorting_paired_v1 --dataset.root=datasets/local/sorting_paired_v1 --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_csp_aux_v1 --job_name=act_csp_aux_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false" \
  "$AUX --config_path=outputs/train/act_csp_aux_v1/checkpoints/last/pretrained_model/train_config.json --resume=true"; then
  grep -a "aux: last" outputs/train_act_csp_aux_v1.log | sed -n '1p;50p;100p;150p;200p;250p;$p'
  to_windows outputs/train/act_csp_aux_v1/checkpoints/300000 act_csp_aux_v1_300k_te && {
    sim aux_csp_300k_seen_s42 "$B --task=$SEEN --policy_checkpoint_path=outputs/train/act_csp_aux_v1_300k_te/pretrained_model"
    sim aux_csp_300k_heldout_s42 "$B --task=$HELD --policy_checkpoint_path=outputs/train/act_csp_aux_v1_300k_te/pretrained_model"
  }
else
  echo "$(date '+%F %T') act_csp_aux_v1 training failed, going on with the csp resume"
fi

# the resume keeps act_csp_v1's own 300k checkpoint; the 600k run writes checkpoints 320000 ... 600000 next to it
if train act_csp_v1 600000 outputs/train_act_csp_v1_resume600k.log \
  "echo 'act_csp_v1 has no last checkpoint, not starting from scratch'; false" \
  "uv run lerobot-train --config_path=outputs/train/act_csp_v1/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=600000"; then
  to_windows outputs/train/act_csp_v1/checkpoints/600000 act_csp_v1_600k_te && \
    sim fix_csp_600k_seen_s42 "$B --task=$SEEN --policy_checkpoint_path=outputs/train/act_csp_v1_600k_te/pretrained_model"
fi
echo "$(date '+%F %T') all done"
