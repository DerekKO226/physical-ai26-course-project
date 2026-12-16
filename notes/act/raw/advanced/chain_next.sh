#!/bin/bash
# 12-16 19:10 (user decision): after chain_s123_main ($1 = its pid), in this order:
#  1. Windows pull (new evaluation configs, --matcher_per_block)
#  2. proposal tests, seed 123, 4 env, 50 episodes: match_ft on new colors; match_ft (per-block reading) on two blocks
#     of one color; control act_cst with the true target on the same same-color scenes (is the motion possible?)
#  3. cperm training 160k -> 300k (resume only), to Windows
#  4. remaining evaluation, all on seed 123 (not 42, the development seed): cperm seen / heldout, match_a0 seen /
#     heldout, cf match_ft / csp / cperm, cst seen / heldout
# Stop adding experiments at the end of 12-17. Ends with "chain_next finished".
PREV=$1
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
echo "$(date '+%F %T') chain_next start; waiting for chain_s123_main pid $PREV"
while kill -0 $PREV 2>/dev/null; do sleep 30; done
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act' < /dev/null
echo "$(date '+%F %T') pull exit=$?; Windows clone at $(git -C $W log --oneline -1)"

sim() {  # name command
  # restart after a pause: a finished rollout is not repeated
  grep -qa "Final success rate" /c/pai/adv/$1.log 2>/dev/null && { echo "$(date '+%F %T') skip $1 (finished)"; return; }
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 123"
T=--task=eval/toy_blocks_color_sorting
CK=--policy_checkpoint_path=outputs/train
MFT="$CK/act_match_ft_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_soft"
MA0="$CK/act_match_a0_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_a0_v1_40k_te/pretrained_model --matcher_soft"
CSP=$CK/act_csp_v1_300k_te/pretrained_model
CST="$CK/act_cst_v1_300k_te/pretrained_model --state_sorting_target"
CPM=$CK/act_csp_cperm_v1_300k_te/pretrained_model

sim match_ft_40k_novel_s123 "$B --eval_rounds=50 ${T}_novel_eval.py $MFT --video_dir=outputs/video/match_ft_novel_s123 --video_every 4"
sim match_ft_40k_same2_s123 "$B --eval_rounds=50 ${T}_same_color_eval.py $MFT --matcher_per_block --video_dir=outputs/video/match_ft_same2_s123 --video_every 4"
sim cst_300k_same2_s123 "$B --eval_rounds=50 ${T}_same_color_eval.py $CST"

out=outputs/train/act_csp_cperm_v1
for try in 1 2 3; do
  [ -d $out/checkpoints/300000 ] && break
  /c/pai/adv/gpu_wait.sh 8000
  echo "$(date '+%F %T') resume cperm try $try from $(readlink $out/checkpoints/last)"
  uv run python scripts/advanced/train_act_cperm.py --cperm_keep 0.2 \
    --config_path=$out/checkpoints/last/pretrained_model/train_config.json --resume=true >> outputs/train_act_csp_cperm_v1.log 2>&1
  echo "$(date '+%F %T') resume cperm exit=$?; checkpoints: $(ls $out/checkpoints | tr '\n' ' ')"
  sleep 30
done
if [ -d $out/checkpoints/300000 ]; then
  D=$W/outputs/train/act_csp_cperm_v1_300k_te
  rm -rf $D; mkdir -p $D; rsync -a $out/checkpoints/300000/pretrained_model $D/
  python3 - $D/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4); print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
  sim cperm_300k_seen_s123 "$B --eval_rounds=50 ${T}_eval.py $CPM"
  sim cperm_300k_heldout_s123 "$B --eval_rounds=50 ${T}_heldout_eval.py $CPM"
else
  echo "$(date '+%F %T') cperm 300k not available, its rollouts are skipped"
fi
sim match_a0_40k_seen_s123 "$B --eval_rounds=50 ${T}_eval.py $MA0"
sim match_a0_40k_heldout_s123 "$B --eval_rounds=50 ${T}_heldout_eval.py $MA0"
sim cf_match_ft_40k_s123 "$B --eval_rounds=60 ${T}_counterfactual_eval.py $MFT"
sim cf_csp_300k_s123 "$B --eval_rounds=60 ${T}_counterfactual_eval.py $CSP"
[ -d $out/checkpoints/300000 ] && sim cf_cperm_300k_s123 "$B --eval_rounds=60 ${T}_counterfactual_eval.py $CPM"
sim cst_300k_seen_s123 "$B --eval_rounds=50 ${T}_eval.py $CST"
sim cst_300k_heldout_s123 "$B --eval_rounds=50 ${T}_heldout_eval.py $CST"
echo "$(date '+%F %T') chain_next finished"
