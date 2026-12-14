#!/bin/bash
# 12-14: re-evaluate after merging the course fixes (damping 10, per-episode seeding, rerender 5; merge 81e3eae).
# 1. let the old chain_eval_csp_cst.sh finish its running rollout (csp seen, old damping), then stop it
# 2. pull the Windows clone, run tests/sim/check_control_alignment.py on the entry and the color sorting eval tasks (GUI: --headless crashes on Windows)
# 3. rollouts (te k 0.01, seed 42 unless noted, 4 env, 50 eps): csp / cs_v1 / cst seen -> entry act_v6 te seeds
#    42 / 0 / 123 / 2026 -> csp / cs_v1 / cst held-out
R=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
W=/c/pai/physical-ai26-course-project
cd $R || exit 1
L=/c/pai/adv/chain_eval_csp_cst.log
until grep -q "end csp_v1_300k_te_seen" $L; do sleep 10; done
main=$(pgrep -f "^/bin/bash /c/pai/adv/chain_eval_csp_cst.sh" | head -1)
if [ -n "$main" ]; then
  kids=$(pgrep -P $main); kill $main; [ -n "$kids" ] && pkill -P $(echo $kids | tr ' ' ',') 2>/dev/null; kill $kids 2>/dev/null
  echo "$(date '+%F %T') stopped old chain (pid $main) after csp seen"
fi
sleep 5; pgrep -f "^/bin/bash /c/pai/adv/chain_eval_csp_cst.sh" >/dev/null && { echo "old chain still running, stop"; exit 1; }
tail -3 $L

powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act' < /dev/null
echo "$(date '+%F %T') Windows clone at $(git -C $W log --oneline -1)"
git -C $W merge-base --is-ancestor 81e3eae HEAD || { echo "Windows clone not updated, stop"; exit 1; }

for t in eval/toy_blocks_collection_eval.py eval/toy_blocks_color_sorting_eval.py; do
  /c/pai/adv/gpu_wait.sh 3500
  n=check_control_$(basename $t .py)
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd tests\sim\check_control_alignment.py --enable_cameras --task $t" > /c/pai/adv/$n.log 2>&1 < /dev/null)
  rc=$?
  echo "$(date '+%F %T') $n exit=$rc"; grep -a -iE "pass|fail|damping|rerender" /c/pai/adv/$n.log | tail -6
  [ $rc = 0 ] || { echo "control check failed, stop"; exit 1; }
done

sim() {
  /c/pai/adv/gpu_wait.sh 3500
  echo "$(date '+%F %T') start $1"
  (cd /c/pai && cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/adv/$1.log 2>&1 < /dev/null)
  echo "$(date '+%F %T') end $1 exit=$?"
  grep -a "num_rerenders\|Final success\|per-episode log:\|Traceback" /c/pai/adv/$1.log | head
  sleep 15
}
B="scripts\rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --step_hz 0 --eval_rounds=50"
SEEN=eval/toy_blocks_color_sorting_eval.py
HELD=eval/toy_blocks_color_sorting_heldout_eval.py
run_cs() {  # model split
  [ $1 = cst ] && X="--state_sorting_target" || X=""
  [ $2 = seen ] && f=$SEEN || f=$HELD
  sim fix_${1}_300k_${2}_s42 "$B --seed 42 $X --task=$f --policy_checkpoint_path=outputs/train/act_${1}_v1_300k_te/pretrained_model"
}
for m in csp cs cst; do run_cs $m seen; done
for s in 42 0 123 2026; do
  sim fix_entry_v6_te_s$s "$B --seed $s --task=eval/toy_blocks_collection_eval.py --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model"
done
for m in csp cs cst; do run_cs $m heldout; done
echo "$(date '+%F %T') all done"
