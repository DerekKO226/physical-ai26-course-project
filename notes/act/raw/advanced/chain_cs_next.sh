#!/bin/bash
# (replaces the eval part of chain_cs_resume.sh, user 12-12 22:40 "按你建議做")
# wait for the act_cs_v1 resume (pid 2870543) -> rollout 600k seen (te k 0.01, seed 42, 50 eps)
# -> record sorting_val (P0 validation set, 40 eps, seed 5) -> rsync to WSL
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
echo "$(date '+%F %T') wait for training"
while kill -0 2870543 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') training ended"; ls outputs/train/act_cs_v1/checkpoints/
[ -d outputs/train/act_cs_v1/checkpoints/600000 ] || { echo "no 600000 checkpoint, stop"; exit 1; }
n=act_cs_v1_600k_te
rm -rf $W/outputs/train/$n; mkdir -p $W/outputs/train/$n
rsync -a outputs/train/act_cs_v1/checkpoints/600000/pretrained_model $W/outputs/train/$n/ || { echo "rsync failed"; exit 1; }
python3 - $W/outputs/train/$n/pretrained_model/config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4); print(p, "te", c["temporal_ensemble_coeff"], c["n_action_steps"])
PY
echo "$(date '+%F %T') start cs_v1_600k_te_seen_s42"
(cd /c/pai && cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --seed 42 --eval_rounds=50 --task=eval/toy_blocks_color_sorting_eval.py --policy_checkpoint_path=outputs/train/$n/pretrained_model" > /c/pai/adv/cs_v1_600k_te_seen_s42.log 2>&1 < /dev/null)
echo "$(date '+%F %T') end rollout exit=$?"
grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/cs_v1_600k_te_seen_s42.log | head
sleep 15
echo "$(date '+%F %T') start record sorting_val"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_cs_val.cmd" > /c/pai/adv/gen_cs_val.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_cs_val.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_val datasets/local/ || { echo "rsync val failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_val > outputs/check_sorting_val.log 2>&1
grep -v Warning outputs/check_sorting_val.log | tail -8
echo "$(date '+%F %T') all done"
