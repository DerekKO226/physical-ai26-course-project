#!/bin/bash
# 12-16 19:00 (user decision): match_ft s42 seen is clearly better, so the main seed 123 results run BEFORE the cperm
# training. Replaces chain_s42.sh / chain_s123.sh (both bash processes stopped; the running match_ft_40k_seen_s42
# simulation keeps going, pid of its wrapper passed as $1).
# 4 env, 50 episodes: match_ft, csp, vcstfix, each seen + heldout. Ends with "chain_s123_main finished".
SIM_PID=$1
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
echo "$(date '+%F %T') chain_s123_main start; waiting for match_ft_40k_seen_s42 pid $SIM_PID; Windows clone at $(git -C $W log --oneline -1)"
while kill -0 $SIM_PID 2>/dev/null; do sleep 10; done
echo "$(date '+%F %T') end match_ft_40k_seen_s42"
grep -a "Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/match_ft_40k_seen_s42.log | head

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
SEEN=--task=eval/toy_blocks_color_sorting_eval.py
HELD=--task=eval/toy_blocks_color_sorting_heldout_eval.py
MFT="--policy_checkpoint_path=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_soft"
CSP=--policy_checkpoint_path=outputs/train/act_csp_v1_300k_te/pretrained_model
V="--policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"

sim match_ft_40k_seen_s123 "$B --eval_rounds=50 $SEEN $MFT"
sim match_ft_40k_heldout_s123 "$B --eval_rounds=50 $HELD $MFT"
sim csp_300k_seen_s123 "$B --eval_rounds=50 $SEEN $CSP"
sim csp_300k_heldout_s123 "$B --eval_rounds=50 $HELD $CSP"
sim vcstfix_seen_s123 "$B --eval_rounds=50 $SEEN $V"
sim vcstfix_heldout_s123 "$B --eval_rounds=50 $HELD $V"
echo "$(date '+%F %T') chain_s123_main finished"
