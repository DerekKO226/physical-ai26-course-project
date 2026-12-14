#!/bin/bash
# 12-15 00:xx (user approved 12-14): counterfactual evaluation after chain_aux2.sh ends.
#  1. pull the Windows clone (counterfactual eval file, commit e209c3f)
#  2. rollout act_csp_v1 300k on eval/toy_blocks_color_sorting_counterfactual_eval.py: 20 scenes x 3 bin rotations
#     (te k 0.01, seed 42, 4 env, 60 episodes)
#  3. the same for act_csp_aux_v2 300k, if chain_aux2 produced it
# Analysis: notes/act/raw/advanced/counterfactual_breakdown.py on the per-episode logs.
W=/c/pai/physical-ai26-course-project
L=/c/pai/adv/chain_aux2.log
until grep -q "all done" $L || ! pgrep -f "^/bin/bash /c/pai/adv/chain_aux2.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') aux2 chain ended: $(tail -1 $L)"
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act' < /dev/null
echo "$(date '+%F %T') Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor e209c3f HEAD || { echo "Windows clone not updated, stop"; exit 1; }
sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=60 --task=eval/toy_blocks_color_sorting_counterfactual_eval.py"
sim cf_csp_300k_s42 "$B --policy_checkpoint_path=outputs/train/act_csp_v1_300k_te/pretrained_model"
if [ -f $W/outputs/train/act_csp_aux_v2_300k_te/pretrained_model/model.safetensors ]; then
  sim cf_aux2_300k_s42 "$B --policy_checkpoint_path=outputs/train/act_csp_aux_v2_300k_te/pretrained_model"
else
  echo "$(date '+%F %T') no act_csp_aux_v2_300k_te, skip its counterfactual run"
fi
echo "$(date '+%F %T') all done"
