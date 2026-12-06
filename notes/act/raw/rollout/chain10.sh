#!/bin/bash
# Chain 10 (2026-12-06): after the v2 recording: render checks with the fixed --render_check (commit 5c16fe9),
# then act_v1 nas50 50 eps with --render_on_demand 3, then act_v1 nas50 50 eps with --rerender_on_reset 1.
REC_PID=873088
echo "$(date -u +%T) waiting for v2 recording (pid $REC_PID)"
while kill -0 $REC_PID 2>/dev/null; do sleep 30; done
echo "$(date -u +%T) recording ended: $(grep -a 'Completed all' /c/pai/gen_v2_extra.log | tail -1)"
sleep 20
cd /c/pai
sim() {  # name, script + args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$?"
  grep -a "\[profile\] [0-9]\|\[render_check\]\|num_rerenders\|Success rate\|success rate\|per-episode log\|Traceback\|Error" /c/pai/$1.log | head -60
  sleep 15
}
BASE="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --step_hz 0"
# A: every-step rendering: does the image depend on render history (TAA)? first check = round start (stale frame)
sim rc_every "$BASE --eval_rounds=1 --render_check 8 --profile_steps 300"
# B: on-demand 3: mid-chunk control must now change; inference images vs A
sim rc_od3 "$BASE --eval_rounds=1 --render_check 12 --profile_steps 300 --render_on_demand 3"
# C: rerender 1 after reset: is the first image of a round fresh after one render?
sim rc_rr1 "$BASE --eval_rounds=1 --render_check 3 --profile_steps 120 --rerender_on_reset 1"
# D: success rate with on-demand 3 (compare act_v1 nas50 every-step 65/150)
sim od3_v1_nas50 "$BASE --eval_rounds=50 --render_on_demand 3"
# E: success rate with rerender on reset (every-step rendering, one variable changed)
sim rr1_v1_nas50 "$BASE --eval_rounds=50 --rerender_on_reset 1"
echo "$(date -u +%T) all done"
