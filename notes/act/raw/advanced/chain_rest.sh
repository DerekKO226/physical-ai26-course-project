#!/bin/bash
# 12-15 12:32 (user approved): replaces chain_vcst.sh and the rest of chain_cf.sh after the 08:03 wait bug (exp log 12.17).
# Waits until chain_aux2.sh (act_csp_aux_v2 training + its seen / held-out rollouts) has exited, checked by process only
# (grepping "all done" in another chain's log matched lines that chains copy from upstream logs), then one sim at a time:
#  1. Visual-CST (act_cst_v1 300k + front-camera target bins): seen (re-run, crashed 08:08), held-out (50 eps), counterfactual (60 eps)
#  2. counterfactual for act_csp_aux_v2 300k (skipped 10:55 because the model did not exist yet)
# te k 0.01, seed 42, 4 env.
W=/c/pai/physical-ai26-course-project
while pgrep -f "^/bin/bash /c/pai/adv/chain_aux2.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_aux2 process gone; last line of its log: $(tail -1 /c/pai/adv/chain_aux2.log)"
echo "$(date '+%F %T') Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor 1a6e81e HEAD && git -C $W merge-base --is-ancestor e209c3f HEAD || { echo "Windows clone not updated, stop"; exit 1; }
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
V="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"
sim vcst_300k_seen_s42 "$V --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py"
sim vcst_300k_heldout_s42 "$V --eval_rounds=50 --task=eval/toy_blocks_color_sorting_heldout_eval.py"
sim cf_vcst_300k_s42 "$V --eval_rounds=60 --task=eval/toy_blocks_color_sorting_counterfactual_eval.py"
if [ -f $W/outputs/train/act_csp_aux_v2_300k_te/pretrained_model/model.safetensors ]; then
  sim cf_aux2_300k_s42 "scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=60 --task=eval/toy_blocks_color_sorting_counterfactual_eval.py --policy_checkpoint_path=outputs/train/act_csp_aux_v2_300k_te/pretrained_model"
else
  echo "$(date '+%F %T') no act_csp_aux_v2_300k_te, skip its counterfactual run"
fi
echo "$(date '+%F %T') chain_rest finished"
