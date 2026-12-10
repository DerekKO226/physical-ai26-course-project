#!/usr/bin/env bash
# Evaluate an ACT checkpoint on the public Toy Blocks Collection eval (simulator environment).
# Usage: run/rollout_act.sh <job_name> [episodes] [checkpoint=last] [extra rollout flags...]
# Measured on RTX 3060: ~2-3 min per 60 s episode (30 episodes ~1-1.5 h).
set -eo pipefail
cd "$(dirname "$0")/.."
JOB=${1:?job name, e.g. toy_act_v2}; N=${2:-30}; CK=${3:-last}
shift $(( $# < 3 ? $# : 3 ))
source scripts/sim_env.sh >/dev/null
exec python scripts/rollout.py \
  --task=eval/toy_blocks_collection_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path="outputs/train/$JOB/checkpoints/$CK/pretrained_model" \
  --device=cuda --enable_cameras --headless \
  --eval_rounds="$N" "$@"
