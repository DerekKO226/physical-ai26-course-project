#!/bin/bash
# 12-16 (user asleep, authorized to continue; user wants an end-to-end architecture, exp log 12.22):
# structured ACT = learned color matcher (scripts/advanced/color_matcher.py) in the loop of act_cst's ACT.
#  1. wait until chain_vdiag is gone and chain_cperm has started training (cperm keeps priority on the GPU)
#  2. sim check of --matcher_target with 1 env, 3 episodes (fits next to one training)
#  3. train act_match_ft_v1 (act_cst_v1 300k + matcher_v1, action + matching loss, 40k) next to cperm
#  4. train act_match_a0_v1 (act_cst_v1 300k + random matcher, action loss only, 40k)
#  5. wait until chain_cperm has exited (its rollouts too), then rollouts seed 42:
#     match_ft seen / heldout / cf; matcher_v1 + frozen act_cst (hard) seen / heldout;
#     Visual-CST v2 (vcstfix) seen / heldout / cf; match_a0 seen / heldout
# Ends with "chain_match finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
while pgrep -f "^/bin/bash /c/pai/adv/chain_vdiag.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_vdiag process gone"
until grep -q "train act_csp_cperm_v1 try" /c/pai/adv/chain_cperm.log; do sleep 60; done
sleep 240
echo "$(date '+%F %T') cperm training started; Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor 5ff9019 HEAD || { echo "Windows clone not updated, stop"; exit 1; }
mkdir -p $W/outputs/matcher && cp outputs/matcher/matcher_v1.pt $W/outputs/matcher/ || exit 1

sim() {  # name gpu-limit command
  /c/pai/adv/gpu_wait.sh $2
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $3" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head
  sleep 15
}
train() {  # name steps log fresh-command resume-command
  local name=$1 steps=$2 log=$3 fresh=$4 resume=$5 out=outputs/train/$1
  for try in 1 2 3; do
    /c/pai/adv/gpu_wait.sh 9000
    if [ -d $out/checkpoints/last ]; then cmd=$resume
    elif [ -d $out/checkpoints ]; then echo "$out has checkpoints but no last, stop"; return 1
    else rm -rf $out; cmd=$fresh; fi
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

B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --step_hz 0 --seed 42"
CST=--policy_checkpoint_path=outputs/train/act_cst_v1_300k_te/pretrained_model
SEEN=--task=eval/toy_blocks_color_sorting_eval.py
HELD=--task=eval/toy_blocks_color_sorting_heldout_eval.py
CF=--task=eval/toy_blocks_color_sorting_counterfactual_eval.py

# 2. sim check of the matcher path (1 env, 3 episodes)
sim matchcheck_cst_seen_s42 9000 "$B --num_envs 1 --eval_rounds=3 $SEEN $CST --matcher_target=outputs/matcher/matcher_v1.pt"

# 3-4. structured ACT trainings (next to cperm)
TM="uv run python scripts/advanced/train_act_match.py --init_frames 20,30,40,50,60 --init_variants 4"
DS="--dataset.repo_id=local/sorting_v1_tgt --dataset.root=datasets/local/sorting_v1_tgt"
COMMON="--policy.path=outputs/train/act_cst_v1/checkpoints/300000/pretrained_model --policy.device=cuda --steps=40000 --save_freq=10000 --num_workers=4 --wandb.enable=false --policy.push_to_hub=false"
ok_ft=0; ok_a0=0
train act_match_ft_v1 40000 outputs/train_act_match_ft_v1.log \
  "$TM --matcher_init outputs/matcher/matcher_v1.pt --match_weight 1 $DS $COMMON --output_dir=outputs/train/act_match_ft_v1 --job_name=act_match_ft_v1" \
  "$TM --matcher_init outputs/matcher/matcher_v1.pt --match_weight 1 --config_path=outputs/train/act_match_ft_v1/checkpoints/last/pretrained_model/train_config.json --resume=true" \
  && to_windows outputs/train/act_match_ft_v1/checkpoints/040000 act_match_ft_v1_40k_te && ok_ft=1
train act_match_a0_v1 40000 outputs/train_act_match_a0_v1.log \
  "$TM --match_weight 0 $DS $COMMON --output_dir=outputs/train/act_match_a0_v1 --job_name=act_match_a0_v1" \
  "$TM --match_weight 0 --config_path=outputs/train/act_match_a0_v1/checkpoints/last/pretrained_model/train_config.json --resume=true" \
  && to_windows outputs/train/act_match_a0_v1/checkpoints/040000 act_match_a0_v1_40k_te && ok_a0=1

# 5. rollouts after chain_cperm (4 env rollouts must not share the GPU with training)
while pgrep -f "^/bin/bash /c/pai/adv/chain_cperm.sh" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') chain_cperm process gone"
B4="$B --num_envs 4"
if [ $ok_ft = 1 ]; then
  M="--policy_checkpoint_path=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_ft_v1_40k_te/pretrained_model --matcher_soft"
  sim match_ft_40k_seen_s42 3500 "$B4 --eval_rounds=50 $SEEN $M"
  sim match_ft_40k_heldout_s42 3500 "$B4 --eval_rounds=50 $HELD $M"
  sim cf_match_ft_40k_s42 3500 "$B4 --eval_rounds=60 $CF $M"
fi
sim matcherv1_cst_seen_s42 3500 "$B4 --eval_rounds=50 $SEEN $CST --matcher_target=outputs/matcher/matcher_v1.pt"
sim matcherv1_cst_heldout_s42 3500 "$B4 --eval_rounds=50 $HELD $CST --matcher_target=outputs/matcher/matcher_v1.pt"
V="$CST --visual_sorting_target=scripts/advanced/visual_sorting_target_model.npz"
sim vcstfix_seen_s42 3500 "$B4 --eval_rounds=50 $SEEN $V"
sim vcstfix_heldout_s42 3500 "$B4 --eval_rounds=50 $HELD $V"
sim cf_vcstfix_s42 3500 "$B4 --eval_rounds=60 $CF $V"
if [ $ok_a0 = 1 ]; then
  M="--policy_checkpoint_path=outputs/train/act_match_a0_v1_40k_te/pretrained_model --matcher_target=outputs/train/act_match_a0_v1_40k_te/pretrained_model --matcher_soft"
  sim match_a0_40k_seen_s42 3500 "$B4 --eval_rounds=50 $SEEN $M"
  sim match_a0_40k_heldout_s42 3500 "$B4 --eval_rounds=50 $HELD $M"
fi
echo "$(date '+%F %T') chain_match finished"
