#!/usr/bin/env bash
# Evaluate a SmolVLA checkpoint on the toy-blocks evaluation task and analyse the failures.
#
#   bash scripts/smolvla/eval.sh <checkpoint_dir> [episodes] [num_envs]   (defaults: 50 1)
#
# e.g. bash scripts/smolvla/eval.sh outputs/train/smolvla_toyblocks_v5/checkpoints/last
#
# Seed 42. Report results from num_envs=1, the graded setup: v5 scored lower with
# num_envs=3 (see docs/smolvla_toyblocks.md). The log goes to outputs/eval/<name>.log and the
# failure analysis to outputs/eval/<name>_analysis.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/sim_env.sh >/dev/null

ckpt=$1
episodes=${2:-50}
envs=${3:-1}
name=$(basename "$(dirname "$(dirname "$ckpt")")")_${episodes}ep_${envs}env
mkdir -p outputs/eval
log=outputs/eval/$name.log

ROLLOUT_DIAG=1 python scripts/rollout.py \
  --task=eval/toy_blocks_collection_eval.py \
  --policy_type=lerobot-smolvla \
  --policy_checkpoint_path=$ckpt/pretrained_model \
  --device=cuda --enable_cameras --headless \
  --eval_rounds=$episodes --seed 42 --num_envs=$envs 2>&1 | tee $log

python scripts/smolvla/analyze_eval.py $log | tee outputs/eval/${name}_analysis.txt
