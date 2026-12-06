#!/bin/bash
# Chain 11 (2026-12-06): after chain10: train act_v2 on toyblocks_v2_merged (v1 47 + v2 149 = 196 eps), fp32 100k steps,
# then copy the last checkpoint to the Windows clone.
CHAIN10_PID=904848
echo "$(date -u +%T) waiting for chain10 (pid $CHAIN10_PID)"
while kill -0 $CHAIN10_PID 2>/dev/null; do sleep 30; done
sleep 10
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date -u +%T) start train act_v2"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v2_merged --dataset.root=datasets/local/toyblocks_v2_merged --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v2 --job_name=act_v2 --steps=100000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_v2.log 2>&1
echo "$(date -u +%T) end train act_v2 exit=$?"
mkdir -p /c/pai/physical-ai26-course-project/outputs/train/act_v2
rsync -a outputs/train/act_v2/checkpoints/last/pretrained_model /c/pai/physical-ai26-course-project/outputs/train/act_v2/ && echo "$(date -u +%T) checkpoint copied"
echo "$(date -u +%T) all done"
