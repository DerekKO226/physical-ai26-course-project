#!/bin/bash
# 12-16 (user approved the reader-fix plan, exp log 12.19): reproduce the Visual-CST misreads of seed 42 with per-step
# readings (progress.visual_steps) and front images of the first 12 steps (outputs/rollout/vdiag/<run>/).
# Voting is unchanged (first 10 steps, per block), so results should match vcst_300k_{seen,heldout}_s42.
# Waits until chain_rest.sh has exited (process check only). Ends with "chain_vdiag finished".
W=/c/pai/physical-ai26-course-project
while pgrep -f "^/bin/bash /c/pai/adv/chain_rest.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_rest process gone"
echo "$(date '+%F %T') Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor d8dda17 HEAD || { echo "Windows clone not updated, stop"; exit 1; }
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
V="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"
sim vdiag_seen_s42 "$V --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py --visual_debug_dir=outputs/rollout/vdiag/seen_s42"
sim vdiag_heldout_s42 "$V --eval_rounds=50 --task=eval/toy_blocks_color_sorting_heldout_eval.py --visual_debug_dir=outputs/rollout/vdiag/heldout_s42"
echo "$(date '+%F %T') chain_vdiag finished"
