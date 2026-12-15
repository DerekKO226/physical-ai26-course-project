#!/bin/bash
# 12-16 (user approved, exp log 12.20): ACT + color-permutation augmentation (scripts/advanced/train_act_cperm.py),
# otherwise the same settings as act_csp_v1 (sorting_paired_v1, 300k, batch 8; num_workers 8 only for loading speed).
# Waits until chain_vdiag.sh has exited (process check only), trains, converts to te k 0.01, then rollouts seed 42:
# seen, held-out (50 eps), counterfactual (60 eps). Ends with "chain_cperm finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
while pgrep -f "^/bin/bash /c/pai/adv/chain_vdiag.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_vdiag process gone"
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
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42"
CP="uv run python scripts/advanced/train_act_cperm.py --cperm_keep 0.2"
if train act_csp_cperm_v1 300000 outputs/train_act_csp_cperm_v1.log \
  "$CP --dataset.repo_id=local/sorting_paired_v1 --dataset.root=datasets/local/sorting_paired_v1 --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_csp_cperm_v1 --job_name=act_csp_cperm_v1 --steps=300000 --save_freq=20000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false" \
  "$CP --config_path=outputs/train/act_csp_cperm_v1/checkpoints/last/pretrained_model/train_config.json --resume=true"; then
  to_windows outputs/train/act_csp_cperm_v1/checkpoints/300000 act_csp_cperm_v1_300k_te && {
    M=--policy_checkpoint_path=outputs/train/act_csp_cperm_v1_300k_te/pretrained_model
    sim cperm_300k_seen_s42 "$B --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py $M"
    sim cperm_300k_heldout_s42 "$B --eval_rounds=50 --task=eval/toy_blocks_color_sorting_heldout_eval.py $M"
    sim cf_cperm_300k_s42 "$B --eval_rounds=60 --task=eval/toy_blocks_color_sorting_counterfactual_eval.py $M"
  }
else
  echo "$(date '+%F %T') act_csp_cperm_v1 training failed"
fi
echo "$(date '+%F %T') chain_cperm finished"
