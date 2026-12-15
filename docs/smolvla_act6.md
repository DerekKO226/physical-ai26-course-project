# SmolVLA on the ACT v6 demonstrations

## Evaluation after the course fixes

Both runs used the same SmolVLA checkpoint and stride 10, with one environment,
60 seconds per episode, and the course's randomized instructions. The simulation
uses course revision `60e3e6e`, including damping 10 for the arm and gripper,
five renders after reset, and randomization by seed and global episode index.

| Seed | Object names | Colors | Total |
| --- | ---: | ---: | ---: |
| 42 | 24/24 | 19/26 | 43/50 (86%) |
| 20261214 | 26/27 | 14/23 | 40/50 (80%) |
| Combined | 50/51 | 33/49 | 83/100 (83%) |

The previous 50/50 measurement used the older simulator and is superseded.
The current results do not establish 90% success. Color instructions account
for 16 of 17 failures. The two instruction groups encountered different layouts,
so this association alone does not identify the cause.

We selected the extra seed after freezing the model and inference settings.
All 100 initial three-block XY layouts were distinct. For each layout we found
the closest training layout using the maximum XY distance across corresponding
blocks. The minimum over episodes was 10.40 mm for seed 42 and 11.73 mm for
seed 20261214. The training comparison uses recorded frame zero, so this check
cannot rule out near-duplicates before physics settling. The public task and
training data share placement centers. These are in-distribution checks and
cannot demonstrate generalization to private settings or exclude overfitting.

## Data and training

Credit goes to Eric Hong for the [198 original state-machine demonstrations](https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6).
The training variant alternates name and color instructions by episode index,
99 demonstrations each. This deterministic assignment can correlate with recording
order. The actions, states and videos are unchanged. The policy consumes the two
cameras, joint positions and task text. Object poses are used only for analysis.

Run from the repository root with the course training environment active.
The commands below describe the training recipe. Existing state-machine data
and checkpoints can be reused after the simulator fixes.

```bash
hf download Eric-Hong/toyblocks-collection-act-v6 --repo-type dataset \
  --revision 288aa9f868a1099ad164ba37af6ddb2e6f397881 --local-dir datasets/act6_source
mkdir -p datasets/local
python scripts/smolvla/act6_language.py datasets/act6_source datasets/local/act6_language
CUDA_VISIBLE_DEVICES=0 bash scripts/smolvla/train.sh act6_language act6_dual
```

The label script requires an unused destination and links to the source videos.
Keep the original dataset. The evaluated checkpoint was trained for 30,000 steps
with batch size 32. Its model.safetensors SHA-256 is
`31a6b9616bcde5f42df610f16e505c9fb7a86f6c0ab4267a62c91e5aab7c952b`.
Download the [v7 checkpoint](https://huggingface.co/daniel1688/smolvla-toyblocks-v7) before evaluation.

```bash
hf download daniel1688/smolvla-toyblocks-v7 --local-dir outputs/train/smolvla_toyblocks_act6_dual/checkpoints/last/pretrained_model
```

## Rollout

Every 10 ticks, the policy predicts 50 actions. The controller averages overlapping
predictions for the current tick and clears them on reset. Omitting the stride
flag retains standard inference. No language override or diagnostic flag was used.
On shared hardware, reserve the GPU before running these commands.

```bash
source scripts/sim_env.sh
ckpt=outputs/train/smolvla_toyblocks_act6_dual/checkpoints/last/pretrained_model
for seed in 42 20261214; do
  CUDA_VISIBLE_DEVICES=0 python scripts/rollout.py \
    --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-smolvla \
    --policy_checkpoint_path="$ckpt" --device=cuda --headless --enable_cameras \
    --num_envs=1 --eval_rounds=50 --seed "$seed" --smolvla_ensemble_stride=10
done
```

In the training environment run `python scripts/smolvla/audit_act6.py datasets/local/act6_language LOG.jsonl --seed 42`
using the printed JSONL path and the corresponding seed. The audit checks the
evaluation file hash, rollout settings, episode completeness and layout distances.
The simulator reported discarded frames during validation. Both runs exited
normally and every completed episode was counted.

## Optional recording

`git fetch origin ACT-Eric` obtains the pinned group recording implementation.
`bash scripts/smolvla/collect_act6.sh check` prepares an isolated recording tree.
It uses the current simulator configuration, removes the old runtime damping
override, and gives the two instructions equal sampling probability.
The script accepts `pilot`, `base` or `extra` for 8, 48 or 152 attempts.
It waits for the shared GPU 0 lock and refuses a busy GPU unless the sole
resident is a known root process explicitly identified by `GPU0_RESIDENT_PID`.
These optional recordings were not used to train the reported checkpoint.
