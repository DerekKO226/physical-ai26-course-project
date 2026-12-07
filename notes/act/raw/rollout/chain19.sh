#!/bin/bash
# Chain 19 (2026-12-07): after chain18. act_v3b fails mostly by stalling (hover above red / holding over the box until
# timeout, experiment_log §10.6); act_v1 trace stalls grow with re-planning frequency (nas25 > nas50 > nas100 = te = 0).
# 2x2: {act_v3b 100k, act_v3b_200k} x {temporal ensembling, nas100}, 50 eps each (every-step rendering, rerender 0,
# seed 42, 4 env), then 8 eps traces for the 100k te / nas100.
echo "$(date -u +%T) waiting for chain18"
until grep -q "all done" /c/pai/chain18.log; do
  pgrep -f "chain18.sh" >/dev/null || { sleep 5; grep -q "all done" /c/pai/chain18.log || { echo "$(date -u +%T) chain18 ended without all done, stop"; exit 1; }; }
  sleep 30
done
W=/c/pai/physical-ai26-course-project
for m in act_v3b act_v3b_200k; do
  test -f $W/outputs/train/$m/pretrained_model/model.safetensors || { echo "no $m checkpoint"; exit 1; }
  rm -rf $W/outputs/train/${m}_te; mkdir -p $W/outputs/train/${m}_te
  cp -r $W/outputs/train/$m/pretrained_model $W/outputs/train/${m}_te/
  python3 - $W/outputs/train/${m}_te/pretrained_model/config.json <<'PY' || { echo "te config failed"; exit 1; }
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
done
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --step_hz 0"
sim act_v3b_te       "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v3b_te/pretrained_model"
sim act_v3b_nas100   "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v3b/pretrained_model --policy_action_horizon=100"
sim act_v3b_200k_te  "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v3b_200k_te/pretrained_model"
sim act_v3b_200k_nas100 "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v3b_200k/pretrained_model --policy_action_horizon=100"
sim trace_v3b_te     "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v3b_te/pretrained_model --trace_dir=outputs/trace/trace_v3b_te --trace_image_every=12"
sim trace_v3b_nas100 "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v3b/pretrained_model --policy_action_horizon=100 --trace_dir=outputs/trace/trace_v3b_nas100 --trace_image_every=12"
echo "$(date -u +%T) all done"
