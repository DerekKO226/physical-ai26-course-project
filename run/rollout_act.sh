#!/usr/bin/env bash
# Evaluate an ACT checkpoint on the public Cup Stacking eval (simulator environment).
# Usage: run/rollout_act.sh <job_name> [episodes] [checkpoint=last] [extra rollout flags...]
# Measured on RTX 3060: ~65 s per 20 s episode (50 episodes ~55 min).
set -eo pipefail
cd "$(dirname "$0")/.."
JOB=${1:?job name, e.g. act_v1}; N=${2:-50}; CK=${3:-last}
shift $(( $# < 3 ? $# : 3 ))
source scripts/sim_env.sh >/dev/null
exec python scripts/rollout.py \
  --task=eval/cup_stacking_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path="outputs/train/$JOB/checkpoints/$CK/pretrained_model" \
  --device=cuda --enable_cameras --headless \
  --eval_rounds="$N" "$@"
