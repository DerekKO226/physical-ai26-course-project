#!/bin/bash
# after sorting_v1 recording: copy to WSL, check, train act_cs_v1 (300k, checkpoint every 20k)
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
echo "$(date '+%F %T') wait for recording"
until grep -q "all done" /c/pai/adv/chain_cs_v1.log; do sleep 60; done
grep -q "record exit 0" /c/pai/adv/chain_cs_v1.log || { echo "recording did not exit 0, stop"; exit 1; }
echo "$(date '+%F %T') recording done: $(grep 'Data Usage' /c/pai/adv/gen_cs_v1.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_v1 datasets/local/ || { echo "rsync failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_v1 > outputs/check_sorting_v1.log 2>&1
grep -v Warning outputs/check_sorting_v1.log | tail -8
tail -1 outputs/check_sorting_v1.log | grep -q "^OK" || { echo "$(date '+%F %T') check has problems, stop"; exit 1; }
echo "$(date '+%F %T') start train act_cs_v1 (300k)"
uv run lerobot-train --dataset.repo_id=local/sorting_v1 --dataset.root=datasets/local/sorting_v1 --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_cs_v1 --job_name=act_cs_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_cs_v1.log 2>&1
echo "$(date '+%F %T') end train exit=$?"
ls outputs/train/act_cs_v1/checkpoints/
echo "all done"
