#!/bin/bash
# Chain 7 (2026-12-05 UTC): after chain6 trains act_v1_aug: speed checks first (rollout step profile with 4 and 1
# envs, commit 8c4bad7; fp32 vs bf16 training speed, 1500 steps each), then evaluate act_v1_aug (50 eps nas50 +
# 8-ep trace), check the pre-grasp-align state machine (v3 candidate, commit 61861fb), then a small 4-env v2 recording test.
CHAIN6_PID=724904
REPO=/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
WIN=/c/pai/physical-ai26-course-project
echo "$(date -u +%T) waiting for chain6 (training act_v1_aug)"
while kill -0 $CHAIN6_PID 2>/dev/null; do sleep 30; done
grep -q "end train act_v1_aug exit=0" /c/pai/chain6.log || { echo "act_v1_aug training did not finish cleanly, stopping"; exit 1; }
sleep 10
if pgrep -f "lerobot-train" >/dev/null; then echo "training still running, stopping"; exit 1; fi

cd $REPO
DS="--dataset.repo_id=local/toyblocks_v1_evalcenter --dataset.root=datasets/local/toyblocks_v1_evalcenter --policy.type=act --policy.device=cuda --wandb.enable=false --policy.push_to_hub=false --save_checkpoint=false --steps=1500"
for prec in no bf16; do
  echo "$(date -u +%T) start bench train precision=$prec"
  rm -rf outputs/bench/train_$prec
  ACCELERATE_MIXED_PRECISION=$prec uv run lerobot-train $DS --output_dir=outputs/bench/train_$prec --job_name=bench_$prec > outputs/bench_train_$prec.log 2>&1
  echo "$(date -u +%T) end bench train precision=$prec exit=$? $(tr '\r' '\n' < outputs/bench_train_$prec.log | grep -a 'Training:' | grep -a '1[34][0-9][0-9]/1500' | tail -1)"
  sleep 5
done

mkdir -p $WIN/outputs/train/act_v1_aug
rsync -a $REPO/outputs/train/act_v1_aug/checkpoints/last/pretrained_model $WIN/outputs/train/act_v1_aug/ || exit 1
echo "$(date -u +%T) copied act_v1_aug checkpoint"

cd /c/pai
sim() {  # name, script + args
  echo "$(date -u +%T) start $1"
  cmd.exe /c "C:\pai\sim.cmd $2" > /c/pai/$1.log 2>&1
  echo "$(date -u +%T) end $1 exit=$? $(grep -a 'Final success' /c/pai/$1.log)"
  if grep -a -q Traceback /c/pai/$1.log; then echo "Traceback in $1 (continuing)"; fi
  sleep 20
}
PROF="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --seed 42 --policy_checkpoint_path=outputs/train/act_v1/pretrained_model --policy_action_horizon=50 --eval_rounds=1 --profile_steps 600"
sim profile_x4 "$PROF --num_envs 4"
grep -a "\[profile\]" /c/pai/profile_x4.log
sim profile_x1 "$PROF --num_envs 1"
grep -a "\[profile\]" /c/pai/profile_x1.log
ROLL="scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 4 --seed 42 --policy_checkpoint_path=outputs/train/act_v1_aug/pretrained_model --policy_action_horizon=50"
sim rollout_x4_v1_aug_nas50 "$ROLL --eval_rounds=50"
rm -rf $WIN/outputs/trace/trace_v1_aug_nas50
sim rollout_trace_v1_aug_nas50 "$ROLL --eval_rounds=8 --trace_dir=outputs/trace/trace_v1_aug_nas50 --trace_image_every=12"
sim diag_v3align "scripts\datagen\diagnose_state_machine.py --num_episodes 32 --num_envs 4 --seed 1 --step_hz 0 --device cuda --enable_cameras --sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60 --out outputs/diagnose/v3align_seed1_x4.jsonl"
grep -a "\[diagnose\]" /c/pai/diag_v3align.log | tail -4
rm -rf $WIN/datasets/local/toyblocks_v2_test
sim gen_v2_test "scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 8 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v2_test --seed 2"
echo "$(date -u +%T) all done"
