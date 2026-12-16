#!/bin/bash
# 12-16 13:55 (user back; user asked for match_ft s42 seen first: "is the new E2E ACT better?").
# Replaces the waiting parts of chain_cperm.sh and chain_match2.sh (both stopped; the cperm training process they
# started keeps running, pid passed as $1):
#  1. wait for the cperm training process; if it did not reach 300k, resume it (up to 3 tries, as chain_cperm)
#  2. cperm 300k -> Windows (te 0.01)
#  3. s42 rollouts, 4 env: match_ft seen FIRST, then cperm seen / heldout / cf, then the rest of chain_match2:
#     match_ft heldout / cf, matcherv1_cst seen / heldout, vcstfix seen / heldout / cf, match_a0 seen / heldout
# 14:20 (after the 14:00 pause): match_ft seen now runs BEFORE resuming the cperm training (GPU is free; pass a dead
# pid, e.g. 1). Ends with "chain_s42 finished".
TRAIN_PID=$1
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
echo "$(date '+%F %T') chain_s42 start; waiting for cperm training pid $TRAIN_PID"
while kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') cperm training process gone; checkpoints: $(ls outputs/train/act_csp_cperm_v1/checkpoints | tr '\n' ' ')"

sim() {  # name command
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  local rc=$?
  echo "$(date '+%F %T') end $1 exit=$rc"
  grep -a "num_rerenders\|matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head
  sleep 15
}
resume() {  # name steps log resume-command: resume only (never a fresh start / rm), up to 3 tries
  local name=$1 steps=$2 log=$3 cmd=$4 out=outputs/train/$1
  for try in 1 2 3; do
    [ -d $out/checkpoints/last ] || { echo "$out has no checkpoints/last, stop"; return 1; }
    /c/pai/adv/gpu_wait.sh 8000
    echo "$(date '+%F %T') resume $name try $try: $cmd"
    eval "$cmd" >> $log 2>&1
    local rc=$?
    echo "$(date '+%F %T') resume $name exit=$rc; checkpoints: $(ls $out/checkpoints | tr '\n' ' ')"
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

B4="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --step_hz 0 --seed 42 --num_envs 4"
SEEN=--task=eval/toy_blocks_color_sorting_eval.py
HELD=--task=eval/toy_blocks_color_sorting_heldout_eval.py
CF=--task=eval/toy_blocks_color_sorting_counterfactual_eval.py
CST=--policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model
MFT="--policy_checkpoint_path=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_soft"
MA0="--policy_checkpoint_path=outputs/train/act_match_a0_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_a0_v1_40k_te/pretrained_model --matcher_soft"
CPM=--policy_checkpoint_path=outputs/train/act_csp_cperm_v1_300k_te/pretrained_model
V="$CST --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"

# 14:20 restart after the user paused everything at 14:00: GPU is free, so match_ft s42 seen runs before the
# cperm training resumes (user wants the E2E ACT answer first)
sim match_ft_40k_seen_s42 "$B4 --eval_rounds=50 $SEEN $MFT"

ok_cperm=0
if [ -d outputs/train/act_csp_cperm_v1/checkpoints/300000 ]; then ok_cperm=1
else
  CP="uv run python scripts/advanced/train_act_cperm.py --cperm_keep 0.2"
  resume act_csp_cperm_v1 300000 outputs/train_act_csp_cperm_v1.log \
    "$CP --config_path=outputs/train/act_csp_cperm_v1/checkpoints/last/pretrained_model/train_config.json --resume=true" \
    && ok_cperm=1
fi
[ $ok_cperm = 1 ] && { to_windows outputs/train/act_csp_cperm_v1/checkpoints/300000 act_csp_cperm_v1_300k_te || ok_cperm=0; }
[ $ok_cperm = 1 ] || echo "$(date '+%F %T') act_csp_cperm_v1 300k not available, cperm rollouts skipped"

if [ $ok_cperm = 1 ]; then
  sim cperm_300k_seen_s42 "$B4 --eval_rounds=50 $SEEN $CPM"
  sim cperm_300k_heldout_s42 "$B4 --eval_rounds=50 $HELD $CPM"
  sim cf_cperm_300k_s42 "$B4 --eval_rounds=60 $CF $CPM"
fi
sim match_ft_40k_heldout_s42 "$B4 --eval_rounds=50 $HELD $MFT"
sim cf_match_ft_40k_s42 "$B4 --eval_rounds=60 $CF $MFT"
sim matcherv1_cst_seen_s42 "$B4 --eval_rounds=50 $SEEN $CST --matcher_target=outputs/matcher/matcher_v1.pt"
sim matcherv1_cst_heldout_s42 "$B4 --eval_rounds=50 $HELD $CST --matcher_target=outputs/matcher/matcher_v1.pt"
sim vcstfix_seen_s42 "$B4 --eval_rounds=50 $SEEN $V"
sim vcstfix_heldout_s42 "$B4 --eval_rounds=50 $HELD $V"
sim cf_vcstfix_s42 "$B4 --eval_rounds=60 $CF $V"
sim match_a0_40k_seen_s42 "$B4 --eval_rounds=50 $SEEN $MA0"
sim match_a0_40k_heldout_s42 "$B4 --eval_rounds=50 $HELD $MA0"
echo "$(date '+%F %T') chain_s42 finished"
