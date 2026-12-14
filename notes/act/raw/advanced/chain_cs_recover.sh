#!/bin/bash
# Replaces chain_cs_next.sh + chain_cs_paired.sh after act_cs_v1 crashed at 532k (12-13 04:09, GPU shared with
# another project). Same steps, plus P2 (run_cst.sh) while waiting for the user's GO_PAIRED:
# resume act_cs_v1 to 600k (retry) -> rollout 600k seen 50 eps -> record sorting_val 40 (seed 5) -> check
# -> record sorting_paired_test 12 (seed 6) -> check --paired -> start P2 -> wait /c/pai/adv/GO_PAIRED (user)
# -> pause P2 unless /c/pai/adv/P2_KEEP exists (4-env recording ~13 GB + training ~6 GB do not fit, exp log 8.2)
# -> record sorting_paired_v1 300 (seed 7) -> check -> resume P2 + train act_csp_v1 300k
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
G=/c/pai/adv/gpu_wait.sh
O=outputs/train/act_cs_v1
for try in 1 2 3 4 5; do
  [ -d $O/checkpoints/600000 ] && break
  $G 8000
  c=$(readlink -f $O/checkpoints/last)
  echo "$(date '+%F %T') resume act_cs_v1 from $c (try $try)"
  uv run lerobot-train --config_path=$c/pretrained_model/train_config.json --resume=true --steps=600000 >> outputs/train_act_cs_v1_resume600k_b.log 2>&1
  echo "$(date '+%F %T') train exit $?"
done
[ -d $O/checkpoints/600000 ] || { echo "no 600000 checkpoint, stop"; exit 1; }

$G 3500
n=act_cs_v1_600k_te
rm -rf $W/outputs/train/$n; mkdir -p $W/outputs/train/$n
rsync -a $O/checkpoints/600000/pretrained_model $W/outputs/train/$n/ || { echo "rsync failed"; exit 1; }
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

$G 3500
echo "$(date '+%F %T') start record sorting_val"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_cs_val.cmd" > /c/pai/adv/gen_cs_val.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_cs_val.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_val datasets/local/ || { echo "rsync val failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_val > outputs/check_sorting_val.log 2>&1
grep -v Warning outputs/check_sorting_val.log | tail -8
echo "$(date '+%F %T') val done"
sleep 15

$G 3500
echo "$(date '+%F %T') start record sorting_paired_test"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_csp_test.cmd" > /c/pai/adv/gen_csp_test.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_csp_test.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_paired_test datasets/local/ || { echo "rsync failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_paired_test --paired > outputs/check_sorting_paired_test.log 2>&1
grep -v Warning outputs/check_sorting_paired_test.log | tail -12
tail -1 outputs/check_sorting_paired_test.log | grep -q "^OK" || { echo "$(date '+%F %T') test check has problems, stop"; exit 1; }

echo "$(date '+%F %T') start P2 (run_cst.sh)"
setsid nohup /bin/bash /c/pai/adv/run_cst.sh >> /c/pai/adv/run_cst.log 2>&1 < /dev/null &
echo "$(date '+%F %T') test OK; wait for /c/pai/adv/GO_PAIRED"
until [ -e /c/pai/adv/GO_PAIRED ]; do sleep 60; done
if [ -e /c/pai/adv/P2_KEEP ]; then
  echo "$(date '+%F %T') P2_KEEP: P2 keeps training during the recording"
elif pgrep -f "run_cst.sh" >/dev/null; then
  pkill -f "/c/pai/adv/run_cst.sh"; sleep 2; pkill -f "lerobot-train.*act_cst_v1"
  while pgrep -f "lerobot-train.*act_cst_v1" >/dev/null; do sleep 5; done
  echo "$(date '+%F %T') P2 paused at $(readlink outputs/train/act_cst_v1/checkpoints/last)"
fi
$G 3500
echo "$(date '+%F %T') start record sorting_paired_v1"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_csp_v1.cmd" > /c/pai/adv/gen_csp_v1.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_csp_v1.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_paired_v1 datasets/local/ || { echo "rsync failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_paired_v1 --paired > outputs/check_sorting_paired_v1.log 2>&1
grep -v Warning outputs/check_sorting_paired_v1.log | tail -12
tail -1 outputs/check_sorting_paired_v1.log | grep -q "^OK" || { echo "$(date '+%F %T') check has problems, stop"; exit 1; }
if ! pgrep -f "run_cst.sh" >/dev/null && [ ! -d outputs/train/act_cst_v1/checkpoints/300000 ]; then
  echo "$(date '+%F %T') resume P2 (run_cst.sh)"
  setsid nohup /bin/bash /c/pai/adv/run_cst.sh >> /c/pai/adv/run_cst.log 2>&1 < /dev/null &
  sleep 120
fi
$G 9000
echo "$(date '+%F %T') start train act_csp_v1 (300k)"
uv run lerobot-train --dataset.repo_id=local/sorting_paired_v1 --dataset.root=datasets/local/sorting_paired_v1 --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_csp_v1 --job_name=act_csp_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_csp_v1.log 2>&1
echo "$(date '+%F %T') end train exit=$?"
echo "all done"
