#!/usr/bin/env bash
# Train ACT on a local Toy Blocks Collection dataset (general environment).
# Usage: run/train_act.sh <dataset_repo_id> <job_name> [steps] [extra lerobot-train flags...]
#   e.g. run/train_act.sh local/toy-blocks-v2 toy_act_v2 60000
# Measured on RTX 3060: ~3.5 steps/s (20k steps ~1.6 h, 100k ~8 h), ~4.7 GB VRAM.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=${1:?dataset repo id, e.g. local/toy-blocks-v2}
JOB=${2:?job name, e.g. toy_act_v2}
STEPS=${3:-20000}
shift $(( $# < 3 ? $# : 3 ))

exec .venv/bin/lerobot-train \
  --dataset.repo_id="$REPO" \
  --dataset.root="datasets/$REPO" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.chunk_size=100 \
  --policy.n_action_steps=100 \
  --policy.push_to_hub=false \
  --steps="$STEPS" \
  --save_freq=$(( STEPS / 4 )) \
  --log_freq=200 \
  --num_workers=8 \
  --output_dir="outputs/train/$JOB" \
  --job_name="$JOB" \
  --wandb.enable=false \
  "$@"
