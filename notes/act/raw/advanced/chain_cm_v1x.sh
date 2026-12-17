#!/bin/bash
# After "chain_cm_v2 finished": is the gain of act_cm_match_v2 only its 40k extra steps (exp log 12.27)?
#  1. act_cm_match_v1x: act_cm_match_v1 + 40k steps with the options of v2 except --decouple / --counterfactual
#  2. its same2 and same1 tests, seed 42, 50 episodes each (the scenes of v1 and v2)
# Ends with "chain_cm_v1x finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
OLD=$(pgrep -f "^/bin/bash /c/pai/adv/chain_cm_v2.sh")
say "start; waiting for chain_cm_v2 (pid $OLD)"
until grep -q "chain_cm_v2 finished" /c/pai/adv/chain_cm_v2.log; do
  kill -0 $OLD 2>/dev/null || { sleep 5; grep -q "chain_cm_v2 finished" /c/pai/adv/chain_cm_v2.log || { say "chain_cm_v2 ended early, stop"; exit 1; }; }
  sleep 10
done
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
train act_cm_match_v1x "--matcher block --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1" matching_v1_tgt 40000 \
  --policy.path=outputs/train/act_cm_match_v1/checkpoints/200000/pretrained_model || { say "v1x training failed"; exit 1; }
to_windows act_cm_match_v1x 40000
P=outputs/train/act_cm_match_v1x_te/pretrained_model
for t in same2 same1; do
  sim cm_match1x_${t}_s42 "scripts\\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_matching_${t}_eval.py --policy_checkpoint_path=$P --matcher_target=$P --matcher_soft --video_dir=outputs/video/cm_match1x_${t}_s42 --video_every 10"
done
say "chain_cm_v1x finished"
