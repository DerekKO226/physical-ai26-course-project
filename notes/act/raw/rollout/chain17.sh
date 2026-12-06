#!/bin/bash
# Chain 17 (2026-12-06): after chain16 (v3b recording): copy v3b_base/v3b_extra to WSL, check, merge into
# toyblocks_v3b_merged (base first, like v2_merged), ingest/verify, train act_v3b (same settings as act_v2:
# fp32, 100k steps), copy the checkpoint, then act_v3b nas50 50 eps (every-step rendering, rerender 0) + 8 eps trace.
P=1181652
echo "$(date -u +%T) waiting for chain16 (pid $P)"
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 10
for d in v3b_extra v3b_base; do
  grep -aq "Completed all" /c/pai/gen_$d.log || { echo "$(date -u +%T) gen_$d not completed, stop"; exit 1; }
done
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R
for d in v3b_extra v3b_base; do
  rsync -a --exclude images $W/datasets/local/toyblocks_$d datasets/local/ || { echo "rsync $d failed"; exit 1; }
  .venv/bin/python notes/act/raw/record/check_record.py datasets/local/toyblocks_$d > outputs/check_$d.log 2>&1
  tail -1 outputs/check_$d.log; head -1 outputs/check_$d.log
  tail -1 outputs/check_$d.log | grep -q "^OK" || { echo "$(date -u +%T) check $d has problems, stop"; exit 1; }
done
echo "$(date -u +%T) merge"
rm -rf datasets/local/toyblocks_v3b_merged
HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/toyblocks_v3b_merged --operation.type merge \
  --operation.repo_ids "['local/toyblocks_v3b_base', 'local/toyblocks_v3b_extra']" > outputs/merge_v3b.log 2>&1 || { echo "merge failed"; exit 1; }
.venv/bin/python notes/act/raw/record/check_record.py datasets/local/toyblocks_v3b_merged > outputs/check_v3b_merged.log 2>&1
head -1 outputs/check_v3b_merged.log; tail -1 outputs/check_v3b_merged.log
tail -1 outputs/check_v3b_merged.log | grep -q "^OK" || { echo "$(date -u +%T) merged check has problems, stop"; exit 1; }
# spot check: merged episode 0 == base episode 0, merged episode n_base == extra episode 0 (actions)
.venv/bin/python - <<'PY' || { echo "spot check failed, stop"; exit 1; }
import numpy as np, pandas as pd, glob
def ep(ds, i):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"datasets/local/{ds}/data/*/*.parquet"))])
    return np.stack(d[d.episode_index == i].sort_values("frame_index")["action"].values), d.episode_index.nunique()
a, nb = ep("toyblocks_v3b_base", 0); m0, nm = ep("toyblocks_v3b_merged", 0)
b, ne = ep("toyblocks_v3b_extra", 0); m1, _ = ep("toyblocks_v3b_merged", nb)
print("episodes base/extra/merged", nb, ne, nm)
assert nm == nb + ne and np.array_equal(a, m0) and np.array_equal(b, m1), "merged != sources"
print("spot check ok")
PY
echo "$(date -u +%T) start train act_v3b"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v3b_merged --dataset.root=datasets/local/toyblocks_v3b_merged --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v3b --job_name=act_v3b --steps=100000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_v3b.log 2>&1 &
TP=$!
for d in v3b_base v3b_extra; do
  uv run python scripts/store.py ingest --dataset datasets/local/toyblocks_$d > outputs/store_$d.log 2>&1
  uv run python scripts/store.py verify --store stores/toyblocks_$d --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl >> outputs/store_$d.log 2>&1
  echo "store $d exit=$?"
done
wait $TP
echo "$(date -u +%T) end train act_v3b exit=$?"
test -f outputs/train/act_v3b/checkpoints/last/pretrained_model/model.safetensors || { echo "no act_v3b checkpoint"; exit 1; }
mkdir -p $W/outputs/train/act_v3b
rsync -a outputs/train/act_v3b/checkpoints/last/pretrained_model $W/outputs/train/act_v3b/ && echo "$(date -u +%T) checkpoint copied"
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Completed all\|Traceback" /c/pai/$1.log | head
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v3b/pretrained_model --policy_action_horizon=50 --step_hz 0"
sim act_v3b_nas50 "$BASE --eval_rounds=50"
sim trace_v3b_nas50 "$BASE --eval_rounds=8 --trace_dir=outputs/trace/trace_v3b_nas50 --trace_image_every=12"
echo "$(date -u +%T) all done"
