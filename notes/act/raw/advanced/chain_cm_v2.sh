#!/bin/bash
# After cm_match_same1_s42 of chain_cm_train.sh (which is then stopped before the control training):
#  1. act_cm_match_v2: act_cm_match_v1 + 40k steps with --decouple 0.8 --counterfactual 0.5 (exp log 12.27)
#  2. development check on same2 and same1 scenes, seed 7, 12 episodes each
#  3. its 4 proposal tests, seed 42, 50 episodes
#  4. control act_cm_plain_v1 (200k) and its 4 tests, as planned in chain_cm_train.sh
# Ends with "chain_cm_v2 finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
DS=matching_v1
OLD=$(pgrep -f "^/bin/bash /c/pai/adv/chain_cm_train.sh")
say "start; waiting for cm_match_same1_s42 (chain pid $OLD)"
until grep -q "end cm_match_same1_s42" /c/pai/adv/chain_cm_train.log; do
  kill -0 $OLD 2>/dev/null || { say "old chain ended early, stop"; exit 1; }
  sleep 1
done
kill $OLD; say "old chain stopped before the control training"
sleep 15
train() {  # job own-options dataset steps policy-option
  local out=outputs/train/$1 last STEPS=$4 CK; CK=$(printf %06d $4)
  for try in 1 2 3 4; do
    [ -d $out/checkpoints/$CK ] && return 0
    last=$out/checkpoints/last/pretrained_model/train_config.json
    say "train $1 try $try $([ -e $last ] && echo "from $(readlink $out/checkpoints/last)")"
    if [ -e $last ]; then
      .venv/bin/python scripts/advanced/train_act_match.py $2 --config_path=$last --resume=true >> outputs/train_$1.log 2>&1
    else
      rm -rf $out
      .venv/bin/python scripts/advanced/train_act_match.py $2 --dataset.repo_id=local/$3 --dataset.root=datasets/local/$3 \
        $5 --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --num_workers=4 \
        --steps=$STEPS --save_freq=$((STEPS > 80000 ? 20000 : STEPS / 4)) --output_dir=$out --job_name=$1 >> outputs/train_$1.log 2>&1
    fi
    say "train $1 exit=$?"
    sleep 20
  done
  [ -d $out/checkpoints/$CK ]
}
to_windows() {  # job steps
  local STEPS=$2 d=$W/outputs/train/$1_te
  rm -rf $d; mkdir -p $d; rsync -a outputs/train/$1/checkpoints/$(printf %06d $STEPS)/pretrained_model $d/
  python3 - $d/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
PY
}
sim() {  # name args
  grep -qa "Final success rate" /c/pai/adv/$1.log 2>/dev/null && { say "skip $1 (finished)"; return; }
  say "start $1"
  /c/pai/adv/sim.sh $1 "$2"
  say "end $1"
  grep -a "matcher target\|Final success\|per-episode log:\|Traceback\|Error" /c/pai/adv/$1.log | head -5
  sleep 10
}
tests() {  # tag policy-args
  for t in seen novel same2 same1; do
    sim $1_${t}_s42 "scripts\\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py $2 --video_dir=outputs/video/$1_${t}_s42 --video_every 10"
  done
}

EV='scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0'
train act_cm_match_v2 "--matcher block --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1 --decouple 0.8 --counterfactual 0.5" ${DS}_tgt 40000 \
  --policy.path=outputs/train/act_cm_match_v1/checkpoints/200000/pretrained_model || { say "v2 training failed"; exit 1; }
to_windows act_cm_match_v2 40000
P=outputs/train/act_cm_match_v2_te/pretrained_model
M="--policy_checkpoint_path=$P --matcher_target=$P --matcher_soft"
for t in same2 same1; do
  sim cm_match2_${t}_s7 "$EV --seed 7 --eval_rounds=12 --task=eval/toy_blocks_color_matching_${t}_eval.py $M"
done
tests cm_match2 "$M"
train act_cm_plain_v1 "--matcher none --recolor 0.8" $DS 200000 --policy.type=act || { say "plain training failed"; exit 1; }
to_windows act_cm_plain_v1 200000
tests cm_plain "--policy_checkpoint_path=outputs/train/act_cm_plain_v1_te/pretrained_model"
say "chain_cm_v2 finished"
