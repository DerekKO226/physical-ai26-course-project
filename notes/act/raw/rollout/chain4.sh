#!/bin/bash
# Chain 4 (2026-12-05): replaces chain3's last run (nas100) with a lift-instrumented nas50 rollout (commit 41ed2d0),
# then trains act_v1_aug in WSL (color-only augmentation, brightness 0.5-1.5) once the GPU is free.
CHAIN3_PID=534521
REPO=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date -u +%T) waiting for chain3 to finish nas25"
while kill -0 $CHAIN3_PID 2>/dev/null; do
  if grep -q "end x4_v1_nas25" /c/pai/chain3.log; then
    grep -q chain3.sh /proc/$CHAIN3_PID/cmdline && kill $CHAIN3_PID && echo "$(date -u +%T) stopped chain3 before nas100"
    break
  fi
  sleep 10
done
sleep 5
if grep -a -q Traceback /c/pai/rollout_x4_v1_te.log /c/pai/rollout_x4_v1_nas25.log 2>/dev/null; then echo "Traceback in chain3, stopping"; exit 1; fi
if powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*rollout.py*" }' | grep -q rollout; then
  echo "a rollout is still running on Windows, stopping"; exit 1
fi

cd /c/pai
name=x4_v1_nas50_lift
echo "$(date -u +%T) start $name"
cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --eval_rounds=50 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50" > /c/pai/rollout_$name.log 2>&1
echo "$(date -u +%T) end $name exit=$? $(grep -a 'Final success' /c/pai/rollout_$name.log)"
sleep 30

cd $REPO
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.5, 1.5]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}, "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}}, "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}}, "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}}}'
echo "$(date -u +%T) start train act_v1_aug"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v1_evalcenter --dataset.root=datasets/local/toyblocks_v1_evalcenter --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v1_aug --job_name=act_v1_aug --steps=100000 --wandb.enable=false --policy.push_to_hub=false --dataset.image_transforms.enable=true "--dataset.image_transforms.tfs=$TFS" > outputs/train_act_v1_aug.log 2>&1
echo "$(date -u +%T) end train act_v1_aug exit=$?"
echo "$(date -u +%T) all done"
