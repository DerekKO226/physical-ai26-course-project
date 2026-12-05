#!/bin/bash
# Chain 9 (2026-12-05 UTC): after chain8: render-check positive control (commit 0e397b2) and the v3 state machine
# diagnose again with the pre-grasp xy shift (commit 87f4aca).
CHAIN8_PID=833454
echo "$(date -u +%T) waiting for chain8"
while kill -0 $CHAIN8_PID 2>/dev/null; do sleep 15; done
sleep 5
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act; git log --oneline -1'
cd /c/pai
sim() {  # name, script + args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[profile\] [0-9]\|\[render_check\]\|\[diagnose\]\|Traceback" /c/pai/$1.log | head -40
  sleep 15
}
sim check_od1_ctrl "scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --eval_rounds=1 --render_check 8 --profile_steps 300 --step_hz 0 --render_on_demand 1"
sim diag_v3align2 "scripts\datagen\diagnose_state_machine.py --num_episodes 32 --num_envs 4 --seed 1 --step_hz 0 --device cuda --enable_cameras --sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60 --out outputs/diagnose/v3align2_seed1_x4.jsonl"
echo "$(date -u +%T) all done"
