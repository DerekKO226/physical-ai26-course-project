#!/usr/bin/env bash
# Fine-tune SmolVLA from smolvla_base on the toy-blocks data (v5 recipe).
#
#   bash scripts/smolvla/train.sh [dataset] [name]     (defaults: toyblocks-all v5)
#
# The VLM stays frozen and the action expert is trained (SmolVLA defaults):
# 30K steps, batch 32, lr 1e-4 with 1K warmup and cosine decay. About 3 h on one 24 GB GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export HF_LEROBOT_HOME=$PWD/datasets

dataset=${1:-toyblocks-all}
name=${2:-v5}
base=${BASE_MODEL:-models/smolvla_base_toyblocks}
[ -d "$base" ] || python scripts/smolvla/prepare_base_model.py "$base"

lerobot-train \
  --dataset.repo_id=local/$dataset \
  --dataset.root=datasets/local/$dataset \
  --policy.path=$base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=32 \
  --steps=30000 \
  --save_freq=10000 \
  --num_workers=2 \
  --output_dir=outputs/train/smolvla_toyblocks_$name \
  --job_name=smolvla_toyblocks_$name \
  --wandb.enable=false
