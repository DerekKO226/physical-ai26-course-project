#!/usr/bin/env bash
# Collect the toy-blocks demonstrations used to train SmolVLA v5.
#
#   bash scripts/smolvla/collect.sh ik       # scripted IK state machine  -> datasets/local/toyblocks-ik
#   bash scripts/smolvla/collect.sh curobo   # cuRobo transit moves       -> datasets/local/toyblocks-curobo
#   bash scripts/smolvla/collect.sh topup    # extra cuRobo demos          -> datasets/local/toyblocks-topup
#
# --planner curobo needs nvidia-curobo 0.7.8 installed in .venv-sim.
# Only successful episodes (the task's toys_in_box term) are recorded, so a run
# records fewer demos than --num_demos attempts. v5 used 116 IK demos and
# 186 + 8 cuRobo demos.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/sim_env.sh >/dev/null
export HF_LEROBOT_HOME=$PWD/datasets

common=(--task HCIS-ToyBlocksCollection-SingleArm-v0 --device cuda --enable_cameras --headless
        --record --use_lerobot_recorder)

case "${1:-}" in
  ik)
    python scripts/datagen/generate.py "${common[@]}" --num_demos 170 --seed 101 \
      --lerobot_dataset_repo_id local/toyblocks-ik ;;
  curobo)
    python scripts/datagen/generate.py "${common[@]}" --planner curobo --num_demos 220 --seed 202 \
      --lerobot_dataset_repo_id local/toyblocks-curobo
    # second run appended to the same dataset
    python scripts/datagen/generate.py "${common[@]}" --planner curobo --num_demos 220 --seed 303 --resume \
      --lerobot_dataset_repo_id local/toyblocks-curobo ;;
  topup)
    python scripts/datagen/generate.py "${common[@]}" --planner curobo --num_demos 10 --seed 404 \
      --lerobot_dataset_repo_id local/toyblocks-topup ;;
  *)
    echo "usage: $0 ik|curobo|topup" >&2; exit 1 ;;
esac
