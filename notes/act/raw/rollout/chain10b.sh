#!/bin/bash
# Chain 10b (2026-12-06): replaces chain10's step E. rc_rr1 showed one render after reset is not enough
# (first image still moves 37.8 after one more render). Wait for D, stop chain10 in its sleep, test rerender 2/3/5.
CHAIN10_PID=904848
echo "$(date -u +%T) waiting for end of od3_v1_nas50"
until grep -q "end od3_v1_nas50" /c/pai/chain10.log; do sleep 2; done
for p in $(pgrep -P $CHAIN10_PID); do
  [ "$(cat /proc/$p/comm)" = "sleep" ] && kill $p
done
kill $CHAIN10_PID; sleep 2
kill -0 $CHAIN10_PID 2>/dev/null && echo "chain10 still alive!" || echo "$(date -u +%T) chain10 stopped"
pgrep -af "rr1_v1_nas50" && echo "WARNING: E started"
sleep 10
cd /c/pai
sim() {  # name, script + args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[profile\] [0-9]\|\[render_check\] step 0 \|num_rerenders\|Traceback\|Error" /c/pai/$1.log | head -20
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --step_hz 0 --eval_rounds=1 --render_check 1 --profile_steps 20"
for n in 2 3 5; do sim rc_rr$n "$BASE --rerender_on_reset $n"; done
echo "$(date -u +%T) all done"
