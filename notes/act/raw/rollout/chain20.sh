#!/bin/bash
# Chain 20 (2026-12-07): after chain19. act_v3b_200k + te = 30/50 (best, §10.10); te improved 23 -> 30 from 100k to 200k.
# 1) 8 eps trace of act_v3b_200k_te (blue failure analysis); 2) resume act_v3b 200k -> 300k (4.3 epoch);
# 3) act_v3b_300k te 50 eps (+ 8 eps trace).
echo "$(date -u +%T) waiting for chain19"
until grep -q "all done" /c/pai/chain19.log; do
  pgrep -f "chain19.sh" >/dev/null || { sleep 5; grep -q "all done" /c/pai/chain19.log || { echo "$(date -u +%T) chain19 ended without all done, stop"; exit 1; }; }
  sleep 30
done
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --step_hz 0"
sim trace_v3b_200k_te "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v3b_200k_te/pretrained_model --trace_dir=outputs/trace/trace_v3b_200k_te --trace_image_every=12"
cd $R
test -f outputs/train/act_v3b/checkpoints/200000/training_state/training_step.json || { echo "no act_v3b 200k training state"; exit 1; }
echo "$(date -u +%T) start resume act_v3b -> 300k"
uv run lerobot-train --config_path=outputs/train/act_v3b/checkpoints/200000/pretrained_model/train_config.json --resume=true --steps=300000 > outputs/train_act_v3b_300k.log 2>&1
echo "$(date -u +%T) end resume exit=$?"
test -f outputs/train/act_v3b/checkpoints/300000/pretrained_model/model.safetensors || { echo "no act_v3b 300k checkpoint"; exit 1; }
rm -rf $W/outputs/train/act_v3b_300k_te; mkdir -p $W/outputs/train/act_v3b_300k_te
rsync -a outputs/train/act_v3b/checkpoints/300000/pretrained_model $W/outputs/train/act_v3b_300k_te/ || { echo "copy failed"; exit 1; }
python3 - $W/outputs/train/act_v3b_300k_te/pretrained_model/config.json <<'PY' || { echo "te config failed"; exit 1; }
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
sim act_v3b_300k_te "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v3b_300k_te/pretrained_model"
sim trace_v3b_300k_te "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v3b_300k_te/pretrained_model --trace_dir=outputs/trace/trace_v3b_300k_te --trace_image_every=12"
echo "$(date -u +%T) all done"
