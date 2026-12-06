#!/bin/bash
# Chain 15 (2026-12-06): after chain14: full v3 recording (pre-grasp align on), same initial conditions as v2:
# v3_extra = seed 2, 4 env, 152 attempts (v2_extra counterpart); v3_base = seed 1, 4 env, 48 attempts (v1 counterpart).
P=1128175
echo "$(date -u +%T) waiting for chain14 (pid $P)"
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 10
cd /c/pai
sim() {
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "Completed all\|Traceback" /c/pai/$1.log | head -3
  grep -ac "fail\." /c/pai/$1.log
  sleep 15
}
V3="--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60"
sim gen_v3_extra "scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 152 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v3_extra --seed 2 $V3"
sim gen_v3_base "scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 48 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v3_base --seed 1 $V3"
echo "$(date -u +%T) all done"
