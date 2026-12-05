#!/bin/bash
# Chain 8 (2026-12-05 UTC): after chain7: sync rollout.py (commit d67d29a), then
# render checks (does a camera image depend on earlier frames?) for every-step rendering and --render_on_demand 1/3,
# speed profiles with the policy fix and on-demand rendering, and a training dataloader worker test (fp32/bf16).
CHAIN7_PID=790877
REPO=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date -u +%T) waiting for chain7"
while kill -0 $CHAIN7_PID 2>/dev/null; do sleep 30; done
sleep 10
if powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*scripts\*.py*" -and $_.Name -like "python*" }' | grep -q python; then
  echo "a simulator script is still running on Windows, stopping"; exit 1
fi
powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act; git log --oneline -1'

cd /c/pai
sim() {  # name, script + args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[profile\]\|\[render_check\]\|Traceback\|Error" /c/pai/$1.log | head -40
  sleep 20
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --eval_rounds=1"
sim check_every   "$BASE --render_check 6 --profile_steps 300"
sim check_od1     "$BASE --render_check 6 --profile_steps 300 --step_hz 0 --render_on_demand 1"
sim check_od3     "$BASE --render_check 6 --profile_steps 300 --step_hz 0 --render_on_demand 3"
sim profile2_every "$BASE --profile_steps 600 --step_hz 0"
sim profile2_od3   "$BASE --profile_steps 600 --step_hz 0 --render_on_demand 3"

cd $REPO
DS="--dataset.repo_id=local/toyblocks_v1_evalcenter --dataset.root=datasets/local/toyblocks_v1_evalcenter --policy.type=act --policy.device=cuda --wandb.enable=false --policy.push_to_hub=false --save_checkpoint=false --steps=1500 --num_workers=12"
for prec in no bf16; do
  echo "$(date -u +%T) start bench train w12 precision=$prec"
  rm -rf outputs/bench/train_w12_$prec
  ACCELERATE_MIXED_PRECISION=$prec uv run lerobot-train $DS --output_dir=outputs/bench/train_w12_$prec --job_name=bench_w12_$prec > outputs/bench_train_w12_$prec.log 2>&1
  echo "$(date -u +%T) end bench train w12 precision=$prec exit=$? $(tr '\r' '\n' < outputs/bench_train_w12_$prec.log | grep -a 'Training:' | grep -a '1[34][0-9][0-9]/1500' | tail -1)"
  sleep 5
done
echo "$(date -u +%T) all done"
