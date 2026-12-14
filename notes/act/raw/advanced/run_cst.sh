#!/bin/bash
# P2: train act_cst_v1 (sorting_v1_tgt, target bin one-hot in state) to 300k; resumes from the last checkpoint and
# retries after a crash. Paused by chain_cs_recover.sh (kills this script, then the training) during 4-env recording.
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
O=outputs/train/act_cst_v1
for try in 1 2 3 4 5 6; do
  [ -d $O/checkpoints/300000 ] && break
  /c/pai/adv/gpu_wait.sh 8000
  if [ -e $O/checkpoints/last ]; then
    c=$(readlink -f $O/checkpoints/last)
    echo "$(date '+%F %T') resume act_cst_v1 from $c (try $try)"
    uv run lerobot-train --config_path=$c/pretrained_model/train_config.json --resume=true --steps=300000 >> outputs/train_act_cst_v1.log 2>&1
  else
    rm -rf $O
    echo "$(date '+%F %T') start act_cst_v1 from scratch (try $try)"
    uv run lerobot-train --dataset.repo_id=local/sorting_v1_tgt --dataset.root=datasets/local/sorting_v1_tgt --policy.type=act --policy.device=cuda --output_dir=$O --job_name=act_cst_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false >> outputs/train_act_cst_v1.log 2>&1
  fi
  echo "$(date '+%F %T') train exit $?"
done
[ -d $O/checkpoints/300000 ] && echo "act_cst_v1 all done" || echo "act_cst_v1 gave up, stop"
