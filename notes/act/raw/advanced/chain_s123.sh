#!/bin/bash
# 12-16 (user asleep, authorized to continue): main evaluation on seed 123 (seed 42 was development data for the
# color readers and the reading window, exp log 12.22). Runs after chain_s42 (12-16 13:55; also waits for chain_match / chain_match2 / chain_cperm).
# 4 env, 50 episodes (cf 60); same --num_envs as seed 42, so episodes pair across models within seed 123.
# Order = priority (stop adding experiments at the end of 12-17):
#   match_ft seen / heldout, csp seen / heldout, cperm seen / heldout, vcstfix seen / heldout,
#   cst seen / heldout, then cf match_ft / csp / cperm.
# A model whose Windows checkpoint is missing is skipped. Ends with "chain_s123 finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
while pgrep -f "^/bin/bash /c/pai/adv/chain_(match2?|s42)\.sh" >/dev/null; do sleep 60; done
while pgrep -f "^/bin/bash /c/pai/adv/chain_cperm.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_match / chain_cperm gone; Windows clone at $(git -C $W log --oneline -1)"

sim() {  # name command
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head
  sleep 15
}
have() { [ -f $W/outputs/train/$1/pretrained_model/config.json ] || { echo "$(date '+%F %T') skip $1 (no checkpoint)"; return 1; }; }

B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 123"
SEEN=--task=eval/toy_blocks_color_sorting_eval.py
HELD=--task=eval/toy_blocks_color_sorting_heldout_eval.py
CF=--task=eval/toy_blocks_color_sorting_counterfactual_eval.py
MFT="--policy_checkpoint_path=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_soft"
CSP=--policy_checkpoint_path=outputs/train/act_csp_v1_300k_te/pretrained_model
CPM=--policy_checkpoint_path=outputs/train/act_csp_cperm_v1_300k_te/pretrained_model
CST=--policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model
V="$CST --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"

have act_match_ft_v1_40k_te && { sim match_ft_40k_seen_s123 "$B --eval_rounds=50 $SEEN $MFT"; sim match_ft_40k_heldout_s123 "$B --eval_rounds=50 $HELD $MFT"; }
have act_csp_v1_300k_te && { sim csp_300k_seen_s123 "$B --eval_rounds=50 $SEEN $CSP"; sim csp_300k_heldout_s123 "$B --eval_rounds=50 $HELD $CSP"; }
have act_csp_cperm_v1_300k_te && { sim cperm_300k_seen_s123 "$B --eval_rounds=50 $SEEN $CPM"; sim cperm_300k_heldout_s123 "$B --eval_rounds=50 $HELD $CPM"; }
have act_cst_v1_300k_te && { sim vcstfix_seen_s123 "$B --eval_rounds=50 $SEEN $V"; sim vcstfix_heldout_s123 "$B --eval_rounds=50 $HELD $V"; }
have act_cst_v1_300k_te && { sim cst_300k_seen_s123 "$B --eval_rounds=50 $SEEN $CST"; sim cst_300k_heldout_s123 "$B --eval_rounds=50 $HELD $CST"; }
have act_match_ft_v1_40k_te && sim cf_match_ft_40k_s123 "$B --eval_rounds=60 $CF $MFT"
have act_csp_v1_300k_te && sim cf_csp_300k_s123 "$B --eval_rounds=60 $CF $CSP"
have act_csp_cperm_v1_300k_te && sim cf_cperm_300k_s123 "$B --eval_rounds=60 $CF $CPM"
echo "$(date '+%F %T') chain_s123 finished"
