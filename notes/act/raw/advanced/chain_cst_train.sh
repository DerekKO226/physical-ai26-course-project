#!/bin/bash
# P2: train act_cst_v1 (sorting_v1_tgt, target bin one-hot in state) once the paired test recording is over,
# so it runs while chain_cs_paired waits for GO_PAIRED and during the sorting_paired_v1 recording.
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
echo "$(date '+%F %T') wait for paired test recording"
until grep -qE "test OK|stop|failed" /c/pai/adv/chain_cs_paired.log; do sleep 60; done
grep -E "test OK|stop|failed" /c/pai/adv/chain_cs_paired.log | tail -1
echo "$(date '+%F %T') start train act_cst_v1 (300k)"
uv run lerobot-train --dataset.repo_id=local/sorting_v1_tgt --dataset.root=datasets/local/sorting_v1_tgt --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_cst_v1 --job_name=act_cst_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_cst_v1.log 2>&1
echo "$(date '+%F %T') end train exit=$?"
echo "all done"
