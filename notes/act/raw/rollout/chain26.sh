#!/bin/bash
# Chain 26 (2026-12-08): v5 demos = v4short + green descends at the v3b depth (_PREGRASP_DESCENT_SPEED_PER_OBJECT
# green 0.000857 m/step x 70; experiment_log 10.17-10.18). Same pipeline as chain24: record v5_extra (seed 2 x 152) +
# v5_base (seed 1 x 48), check, merge, train act_v5 200k, te / nas50 50 eps, traces; then a second 50-eps te run for
# act_v5 and act_v4 (report CIs).
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
gen() {
  echo "$(date -u +%T) start gen_$1"
  (cd /c/pai && cmd.exe /c "C:\pai\gen_$1.cmd" > /c/pai/gen_$1.log 2>&1)
  echo "$(date -u +%T) end gen_$1 exit=$?"
  grep -a "Completed all\|Traceback" /c/pai/gen_$1.log | head -3
  sleep 15
}
gen v5_extra
gen v5_base
for d in v5_extra v5_base; do
  grep -aq "Completed all" /c/pai/gen_$d.log || { echo "$(date -u +%T) gen_$d not completed, stop"; exit 1; }
done
cd $R
for d in v5_extra v5_base; do
  rsync -a --exclude images $W/datasets/local/toyblocks_$d datasets/local/ || { echo "rsync $d failed"; exit 1; }
  .venv/bin/python notes/act/raw/record/check_record.py datasets/local/toyblocks_$d > outputs/check_$d.log 2>&1
  head -1 outputs/check_$d.log; tail -1 outputs/check_$d.log
  tail -1 outputs/check_$d.log | grep -q "^OK" || { echo "$(date -u +%T) check $d has problems, stop"; exit 1; }
done
echo "$(date -u +%T) merge"
rm -rf datasets/local/toyblocks_v5_merged
HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/toyblocks_v5_merged --operation.type merge \
  --operation.repo_ids "['local/toyblocks_v5_base', 'local/toyblocks_v5_extra']" > outputs/merge_v5.log 2>&1 || { echo "merge failed"; exit 1; }
.venv/bin/python notes/act/raw/record/check_record.py datasets/local/toyblocks_v5_merged > outputs/check_v5_merged.log 2>&1
head -1 outputs/check_v5_merged.log; tail -1 outputs/check_v5_merged.log
tail -1 outputs/check_v5_merged.log | grep -q "^OK" || { echo "$(date -u +%T) merged check has problems, stop"; exit 1; }
.venv/bin/python - <<'PY' || { echo "spot check failed, stop"; exit 1; }
import numpy as np, pandas as pd, glob
def ep(ds, i):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"datasets/local/{ds}/data/*/*.parquet"))])
    return np.stack(d[d.episode_index == i].sort_values("frame_index")["action"].values), d.episode_index.nunique()
a, nb = ep("toyblocks_v5_base", 0); m0, nm = ep("toyblocks_v5_merged", 0)
b, ne = ep("toyblocks_v5_extra", 0); m1, _ = ep("toyblocks_v5_merged", nb)
print("episodes base/extra/merged", nb, ne, nm)
assert nm == nb + ne and np.array_equal(a, m0) and np.array_equal(b, m1), "merged != sources"
print("spot check ok")
PY
echo "$(date -u +%T) start train act_v5 (200k)"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v5_merged --dataset.root=datasets/local/toyblocks_v5_merged --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v5 --job_name=act_v5 --steps=200000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_v5.log 2>&1 &
TP=$!
for d in v5_base v5_extra; do
  uv run python scripts/store.py ingest --dataset datasets/local/toyblocks_$d > outputs/store_$d.log 2>&1
  uv run python scripts/store.py verify --store stores/toyblocks_$d --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl >> outputs/store_$d.log 2>&1
  echo "store $d exit=$?"
done
wait $TP
echo "$(date -u +%T) end train act_v5 exit=$?"
test -f outputs/train/act_v5/checkpoints/200000/pretrained_model/model.safetensors || { echo "no act_v5 200k checkpoint"; exit 1; }
for s in 100000 200000; do
  m=act_v5; [ $s = 100000 ] && m=act_v5_100k
  mkdir -p $W/outputs/train/$m
  rsync -a outputs/train/act_v5/checkpoints/$s/pretrained_model $W/outputs/train/$m/ || { echo "copy $s failed"; exit 1; }
done
rm -rf $W/outputs/train/act_v5_te; mkdir -p $W/outputs/train/act_v5_te
cp -r $W/outputs/train/act_v5/pretrained_model $W/outputs/train/act_v5_te/
python3 - $W/outputs/train/act_v5_te/pretrained_model/config.json <<'PY' || { echo "te config failed"; exit 1; }
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
echo "$(date -u +%T) checkpoints copied"
sim() {
  echo "$(date -u +%T) start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1)
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --step_hz 0"
sim act_v5_te     "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v5_te/pretrained_model"
sim act_v5_nas50  "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v5/pretrained_model --policy_action_horizon=50"
sim trace_v5_te    "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v5_te/pretrained_model --trace_dir=outputs/trace/trace_v5_te --trace_image_every=12"
sim trace_v5_nas50 "$BASE --eval_rounds=8 --policy_checkpoint_path=outputs/train/act_v5/pretrained_model --policy_action_horizon=50 --trace_dir=outputs/trace/trace_v5_nas50 --trace_image_every=12"
sim act_v5_te_r2 "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v5_te/pretrained_model"
sim act_v4_te_r2 "$BASE --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v4_te/pretrained_model"
cd $R
for t in trace_v5_te trace_v5_nas50; do rsync -a $W/outputs/trace/$t outputs/trace/ && echo "$t copied"; done
echo "$(date -u +%T) all done"
