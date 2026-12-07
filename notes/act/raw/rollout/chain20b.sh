#!/bin/bash
# Chain 20b (2026-12-07): replaces chain20. With te (k=0.01, ~uniform over 100 predictions, older slightly heavier) blue
# failures close with the hand stalled 11.8-12.5 cm above the block (lifted: 10.2-11.2; nas50: 9.3-9.8). Screen te
# coefficients on act_v3b_200k with 8 eps traces (blue close height), k = 0.01 / 0 / -0.01 / -0.03 (negative = newer
# predictions weigh more), then resume act_v3b 200k -> 300k.
echo "$(date -u +%T) waiting for chain19"
until grep -q "all done" /c/pai/chain19.log; do
  pgrep -f "chain19.sh" >/dev/null || { sleep 5; grep -q "all done" /c/pai/chain19.log || { echo "$(date -u +%T) chain19 ended without all done, stop"; exit 1; }; }
  sleep 30
done
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
mkte() {  # mkte <src model> <dst model> <k>
  rm -rf $W/outputs/train/$2; mkdir -p $W/outputs/train/$2
  cp -r $W/outputs/train/$1/pretrained_model $W/outputs/train/$2/
  python3 - $W/outputs/train/$2/pretrained_model/config.json $3 <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["temporal_ensemble_coeff"] = float(sys.argv[2]); c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
}
mkte act_v3b_200k act_v3b_200k_te0 0.0 || exit 1
mkte act_v3b_200k act_v3b_200k_tem01 -0.01 || exit 1
mkte act_v3b_200k act_v3b_200k_tem03 -0.03 || exit 1
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --step_hz 0 --eval_rounds=8 --trace_image_every=12"
for m in act_v3b_200k_te act_v3b_200k_te0 act_v3b_200k_tem01 act_v3b_200k_tem03; do
  sim trace_${m#act_} "$BASE --policy_checkpoint_path=outputs/train/$m/pretrained_model --trace_dir=outputs/trace/trace_${m#act_}"
done
cd $R
test -f outputs/train/act_v3b/checkpoints/200000/training_state/training_step.json || { echo "no act_v3b 200k training state"; exit 1; }
echo "$(date -u +%T) start resume act_v3b -> 300k"
uv run lerobot-train --config_path=outputs/train/act_v3b/checkpoints/200000/pretrained_model/train_config.json --resume=true --steps=300000 > outputs/train_act_v3b_300k.log 2>&1
echo "$(date -u +%T) end resume exit=$?"
test -f outputs/train/act_v3b/checkpoints/300000/pretrained_model/model.safetensors || { echo "no act_v3b 300k checkpoint"; exit 1; }
mkdir -p $W/outputs/train/act_v3b_300k
rsync -a outputs/train/act_v3b/checkpoints/300000/pretrained_model $W/outputs/train/act_v3b_300k/ && echo "$(date -u +%T) 300k checkpoint copied"
echo "$(date -u +%T) all done"
