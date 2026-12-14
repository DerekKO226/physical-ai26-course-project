#!/bin/bash
# 12-15 00:xx (user approved 12-14): Visual-CST evaluation, after chain_eval_fixed.sh and before chain_aux2's training.
# act_cst_v1 300k with the target bins read from the front camera (scripts/advanced/visual_sorting_target.py,
# rollout --visual_sorting_target): seen, held-out (50 eps), counterfactual (60 eps = 20 scenes x 3); te k 0.01, seed 42, 4 env.
W=/c/pai/physical-ai26-course-project
L=/c/pai/adv/chain_eval_fixed.log
until grep -q "all done" $L || ! pgrep -f "^/bin/bash /c/pai/adv/chain_eval_fixed.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') eval chain ended: $(tail -1 $L)"
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act' < /dev/null
echo "$(date '+%F %T') Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor 1a6e81e HEAD || { echo "Windows clone not updated, stop"; exit 1; }
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"
sim vcst_300k_seen_s42 "$B --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py"
sim vcst_300k_heldout_s42 "$B --eval_rounds=50 --task=eval/toy_blocks_color_sorting_heldout_eval.py"
sim cf_vcst_300k_s42 "$B --eval_rounds=60 --task=eval/toy_blocks_color_sorting_counterfactual_eval.py"
echo "$(date '+%F %T') all done"
