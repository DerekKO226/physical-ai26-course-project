#!/bin/bash
# Chain 18 (2026-12-07): after chain17: resume act_v3b from 100k to 200k (ACT has no LR scheduler, so this equals
# training longer; resume verified on a copy of act_v2), copy the 200k checkpoint as act_v3b_200k, then
# nas50 50 eps (every-step rendering, rerender 0, seed 42) + 8 eps trace. Rules out under-training (100k = 1.44 epoch).
echo "$(date -u +%T) waiting for chain17"
until grep -q "all done" /c/pai/chain17.log; do
  pgrep -f "chain17.sh" >/dev/null || { sleep 5; grep -q "all done" /c/pai/chain17.log || { echo "$(date -u +%T) chain17 ended without all done, stop"; exit 1; }; }
  sleep 30
done
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R
test -f outputs/train/act_v3b/checkpoints/100000/training_state/training_step.json || { echo "no act_v3b 100k training state"; exit 1; }
echo "$(date -u +%T) start resume act_v3b -> 200k"
uv run lerobot-train --config_path=outputs/train/act_v3b/checkpoints/100000/pretrained_model/train_config.json --resume=true --steps=200000 > outputs/train_act_v3b_200k.log 2>&1
echo "$(date -u +%T) end resume exit=$?"
test -f outputs/train/act_v3b/checkpoints/200000/pretrained_model/model.safetensors || { echo "no act_v3b 200k checkpoint"; exit 1; }
mkdir -p $W/outputs/train/act_v3b_200k
rsync -a outputs/train/act_v3b/checkpoints/200000/pretrained_model $W/outputs/train/act_v3b_200k/ && echo "$(date -u +%T) checkpoint copied"
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v3b_200k/pretrained_model --policy_action_horizon=50 --step_hz 0"
sim act_v3b_200k_nas50 "$BASE --eval_rounds=50"
sim trace_v3b_200k_nas50 "$BASE --eval_rounds=8 --trace_dir=outputs/trace/trace_v3b_200k_nas50 --trace_image_every=12"
echo "$(date -u +%T) all done"
