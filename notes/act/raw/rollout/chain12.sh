#!/bin/bash
# Chain 12 (2026-12-06): E = act_v1 nas50 50 eps every-step rendering with --rerender_on_reset 3 (chain10d: 3 renders
# make the round-start image fresh from round 2 on), then train act_v2 on toyblocks_v2_merged and copy the checkpoint.
cd /c/pai
echo "$(date -u +%T) start rr3_v1_nas50"
cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --step_hz 0 --eval_rounds=50 --rerender_on_reset 3" > /c/pai/rr3_v1_nas50.log 2>&1
echo "$(date -u +%T) end rr3_v1_nas50 exit=$?"
grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/rr3_v1_nas50.log
sleep 20
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date -u +%T) start train act_v2"
uv run lerobot-train --dataset.repo_id=local/toyblocks_v2_merged --dataset.root=datasets/local/toyblocks_v2_merged --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v2 --job_name=act_v2 --steps=100000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_v2.log 2>&1
echo "$(date -u +%T) end train act_v2 exit=$?"
mkdir -p /c/pai/physical-ai26-course-project/outputs/train/act_v2
rsync -a outputs/train/act_v2/checkpoints/last/pretrained_model /c/pai/physical-ai26-course-project/outputs/train/act_v2/ && echo "$(date -u +%T) checkpoint copied"
echo "$(date -u +%T) all done"
