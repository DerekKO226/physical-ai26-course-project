#!/bin/bash
# Toy Blocks Color Matching (group proposal setting): after chain_cm_record.sh
#  1. matching_v1 to WSL, check_sorting --matching (must end with OK)
#  2. main model act_cm_match_v1: BlockMatcher + ACT from scratch, action + matching loss, random recoloring, 200k steps
#  3. its 4 proposal tests: seed 42, 4 env, 50 episodes each, te k 0.01
#  4. control act_cm_plain_v1: plain ACT, same data, same recoloring, 200k steps; the same 4 tests
# Ends with "chain_cm_train finished".
W=/c/pai/physical-ai26-course-project
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project || exit 1
say() { echo "$(date '+%F %T') $*"; }
DS=matching_v1
say "start; waiting for the recording"
while pgrep -f "^/bin/bash /c/pai/adv/chain_cm_record.sh" >/dev/null; do sleep 10; done
grep -q "recording finished" /c/pai/adv/chain_cm_record.log || { say "no recording, stop"; exit 1; }
rsync -a --exclude images $W/datasets/local/$DS datasets/local/
CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/$DS --matching --max_hold 40 > outputs/check_$DS.log 2>&1
tail -25 outputs/check_$DS.log
tail -1 outputs/check_$DS.log | grep -q "^OK" || { say "dataset check failed, stop"; exit 1; }
[ -d datasets/local/${DS}_tgt ] || .venv/bin/python scripts/advanced/add_sorting_target_state.py datasets/local/$DS datasets/local/${DS}_tgt | tail -1

STEPS=200000
train() {  # job own-options dataset
  local out=outputs/train/$1 last
  for try in 1 2 3 4; do
    [ -d $out/checkpoints/$STEPS ] && return 0
    last=$out/checkpoints/last/pretrained_model/train_config.json
    say "train $1 try $try $([ -e $last ] && echo "from $(readlink $out/checkpoints/last)")"
    if [ -e $last ]; then
      .venv/bin/python scripts/advanced/train_act_match.py $2 --config_path=$last --resume=true >> outputs/train_$1.log 2>&1
    else
      rm -rf $out
      .venv/bin/python scripts/advanced/train_act_match.py $2 --dataset.repo_id=local/$3 --dataset.root=datasets/local/$3 \
        --policy.type=act --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --num_workers=4 \
        --steps=$STEPS --save_freq=20000 --output_dir=$out --job_name=$1 >> outputs/train_$1.log 2>&1
    fi
    say "train $1 exit=$?"
    sleep 20
  done
  [ -d $out/checkpoints/$STEPS ]
}
to_windows() {  # job
  local d=$W/outputs/train/$1_200k_te
  rm -rf $d; mkdir -p $d; rsync -a outputs/train/$1/checkpoints/$STEPS/pretrained_model $d/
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
/c/pai/adv/pull.sh
train act_cm_match_v1 "--matcher block --match_weight 1 --recolor 0.8 --init_frames 20,30,40,50,60 --init_variants 1" ${DS}_tgt || { say "main training failed"; exit 1; }
to_windows act_cm_match_v1
P=outputs/train/act_cm_match_v1_200k_te/pretrained_model
tests cm_match "--policy_checkpoint_path=$P --matcher_target=$P --matcher_soft"
train act_cm_plain_v1 "--matcher none --recolor 0.8" $DS || { say "plain training failed"; exit 1; }
to_windows act_cm_plain_v1
tests cm_plain "--policy_checkpoint_path=outputs/train/act_cm_plain_v1_200k_te/pretrained_model"
say "chain_cm_train finished"
