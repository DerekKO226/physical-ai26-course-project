#!/bin/bash
# Chain 6 (2026-12-06): resume after the user paused chain5: the te trace rollout (8 episodes), then train act_v1_aug.
REPO=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
cd /c/pai
rm -rf /c/pai/physical-ai26-course-project/outputs/trace/trace_v1_te
name=trace_v1_te
echo "$(date -u +%T) start $name"
cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --eval_rounds=8 --seed 42 --policy_checkpoint_path=outputs/train/act_v1_te/pretrained_model --trace_dir=outputs/trace/$name --trace_image_every=12" > /c/pai/rollout_$name.log 2>&1
echo "$(date -u +%T) end $name exit=$? $(grep -a 'Final success' /c/pai/rollout_$name.log)"
sleep 20

cd $REPO
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.5, 1.5]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}, "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}}, "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}}, "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}}}'
echo "$(date -u +%T) start train act_v1_aug"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v1_evalcenter --dataset.root=datasets/local/toyblocks_v1_evalcenter --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v1_aug --job_name=act_v1_aug --steps=100000 --wandb.enable=false --policy.push_to_hub=false --dataset.image_transforms.enable=true "--dataset.image_transforms.tfs=$TFS" > outputs/train_act_v1_aug.log 2>&1
echo "$(date -u +%T) end train act_v1_aug exit=$?"
echo "$(date -u +%T) all done"
