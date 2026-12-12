#!/bin/bash
# P1 paired layouts (user 12-12 22:40 "按你建議做"): after chain_cs_next.sh, test-record 12 paired eps (seed 6) and
# check them; the formal 300 eps (seed 7) + training act_csp_v1 300k start only once /c/pai/adv/GO_PAIRED exists
# (the user has looked at the test recording).
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
echo "$(date '+%F %T') wait for chain_cs_next"
until grep -q "all done" /c/pai/adv/chain_cs_next.log; do
  pgrep -f chain_cs_next.sh >/dev/null || { echo "chain_cs_next ended without all done, stop"; exit 1; }
  sleep 60
done
echo "$(date '+%F %T') start record sorting_paired_test"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_csp_test.cmd" > /c/pai/adv/gen_csp_test.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_csp_test.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_paired_test datasets/local/ || { echo "rsync failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_paired_test --paired > outputs/check_sorting_paired_test.log 2>&1
grep -v Warning outputs/check_sorting_paired_test.log | tail -12
tail -1 outputs/check_sorting_paired_test.log | grep -q "^OK" || { echo "$(date '+%F %T') test check has problems, stop"; exit 1; }
echo "$(date '+%F %T') test OK; wait for /c/pai/adv/GO_PAIRED"
until [ -f /c/pai/adv/GO_PAIRED ]; do sleep 60; done
echo "$(date '+%F %T') start record sorting_paired_v1"
(cd /c/pai && cmd.exe /c "C:\pai\adv\gen_csp_v1.cmd" > /c/pai/adv/gen_csp_v1.log 2>&1 < /dev/null)
echo "$(date '+%F %T') record exit $? $(grep -a 'Data Usage' /c/pai/adv/gen_csp_v1.log | tail -1)"
rsync -a --exclude images $W/datasets/local/sorting_paired_v1 datasets/local/ || { echo "rsync failed"; exit 1; }
.venv/bin/python notes/act/raw/advanced/check_sorting.py datasets/local/sorting_paired_v1 --paired > outputs/check_sorting_paired_v1.log 2>&1
grep -v Warning outputs/check_sorting_paired_v1.log | tail -12
tail -1 outputs/check_sorting_paired_v1.log | grep -q "^OK" || { echo "$(date '+%F %T') check has problems, stop"; exit 1; }
echo "$(date '+%F %T') start train act_csp_v1 (300k)"
uv run lerobot-train --dataset.repo_id=local/sorting_paired_v1 --dataset.root=datasets/local/sorting_paired_v1 --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_csp_v1 --job_name=act_csp_v1 --steps=300000 --save_freq=20000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_act_csp_v1.log 2>&1
echo "$(date '+%F %T') end train exit=$?"
ls outputs/train/act_csp_v1/checkpoints/
echo "all done"
