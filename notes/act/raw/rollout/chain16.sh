#!/bin/bash
# Chain 16 (2026-12-06): full v3b recording (pre-grasp align + DART-style approach perturbation 0-3 cm, commit b02940a),
# same initial conditions as v2/v3: v3b_extra = seed 2, 4 env, 152 attempts; v3b_base = seed 1, 4 env, 48 attempts.
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "Completed all\|Traceback" /c/pai/$1.log | head -3
  grep -ac "fail\." /c/pai/$1.log
  sleep 15
}
V3B="--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60 --sm_const _PREGRASP_PERTURB_MAX_M=0.03"
sim gen_v3b_extra "scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 152 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v3b_extra --seed 2 $V3B"
sim gen_v3b_base "scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 48 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v3b_base --seed 1 $V3B"
echo "$(date -u +%T) all done"
