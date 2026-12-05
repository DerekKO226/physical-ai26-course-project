#!/bin/bash
# Chain 5 (2026-12-05): after chain4's nas50_lift rollout, stop chain4 before it trains, run short per-step-traced
# rollouts (commit e566f1b; act_v1 nas25 / nas50 / nas100 and te, 8 episodes each), then train act_v1_aug.
CHAIN4_PID=586458
REPO=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date -u +%T) waiting for chain4 to finish nas50_lift"
while kill -0 $CHAIN4_PID 2>/dev/null; do
  if grep -q "end x4_v1_nas50_lift" /c/pai/chain4.log; then
    grep -q chain4.sh /proc/$CHAIN4_PID/cmdline && kill $CHAIN4_PID && echo "$(date -u +%T) stopped chain4 before training"
    break
  fi
  sleep 5
done
sleep 5
if pgrep -f "lerobot-train" >/dev/null; then echo "training already running, stopping"; exit 1; fi
if powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*rollout.py*" }' | grep -q rollout; then
  echo "a rollout is still running on Windows, stopping"; exit 1
fi

cd /c/pai
run() {  # name, checkpoint, extra args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --eval_rounds=8 --seed 42 --policy_checkpoint_path=outputs/train/$2/pretrained_model --trace_dir=outputs/trace/$1 --trace_image_every=12 $3" > /c/pai/rollout_$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$? $(grep -a 'Final success' /c/pai/rollout_$1.log)"
  if grep -a -q Traceback /c/pai/rollout_$1.log; then echo "Traceback in $1 (continuing)"; fi
  sleep 20
}
run trace_v1_nas50  act_v1    "--policy_action_horizon=50"
run trace_v1_nas25  act_v1    "--policy_action_horizon=25"
run trace_v1_nas100 act_v1    ""
run trace_v1_te     act_v1_te ""

cd $REPO
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.5, 1.5]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}, "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}}, "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}}, "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}}}'
echo "$(date -u +%T) start train act_v1_aug"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v1_evalcenter --dataset.root=datasets/local/toyblocks_v1_evalcenter --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v1_aug --job_name=act_v1_aug --steps=100000 --wandb.enable=false --policy.push_to_hub=false --dataset.image_transforms.enable=true "--dataset.image_transforms.tfs=$TFS" > outputs/train_act_v1_aug.log 2>&1
echo "$(date -u +%T) end train act_v1_aug exit=$?"
echo "$(date -u +%T) all done"
