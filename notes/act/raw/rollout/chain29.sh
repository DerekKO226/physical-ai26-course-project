#!/bin/bash
# Chain 29 (2026-12-09): act_v6 100k + te, 50 eps (training length for the report; 200k te = 100/100)
echo "$(date -u +%T) start act_v6_100k_te"
(cd /c/pai && cmd.exe /c "C:\pai\sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --step_hz 0 --eval_rounds=50 --policy_checkpoint_path=outputs/train/act_v6_100k_te/pretrained_model" > /c/pai/act_v6_100k_te.log 2>&1 < /dev/null)
echo "$(date -u +%T) end act_v6_100k_te exit=$?"
grep -a "Final success\|per-episode log:\|Traceback" /c/pai/act_v6_100k_te.log | head
echo "$(date -u +%T) all done"
