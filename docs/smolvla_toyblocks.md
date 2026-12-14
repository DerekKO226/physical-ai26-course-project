# SmolVLA on Toy Blocks Collection

SmolVLA fine-tuned from `lerobot/smolvla_base` to put the three toy blocks into the storage box.
The [current dual-instruction experiment](smolvla_act6.md) achieved **43/50 on seed 42**
and **40/50 on seed 20261214** under the corrected course simulator.
The v5 results below are historical. The older simulator used different damping and reset behavior.

The v5 checkpoint is on Hugging Face: [daniel1688/smolvla-toyblocks-v5](https://huggingface.co/daniel1688/smolvla-toyblocks-v5).

```bash
hf download daniel1688/smolvla-toyblocks-v5 --local-dir outputs/train/smolvla_toyblocks_v5/checkpoints/last/pretrained_model
```

## Reproduce

```bash
# 1. Demonstrations (needs nvidia-curobo 0.7.8 in .venv-sim for the cuRobo runs)
bash scripts/smolvla/collect.sh ik
bash scripts/smolvla/collect.sh curobo
bash scripts/smolvla/collect.sh topup

# 2. Training sets: toyblocks-curobo-only (194 episodes) and toyblocks-all (310 episodes)
uv run python scripts/smolvla/merge_datasets.py

# 3. Fine-tune from smolvla_base (prepares models/smolvla_base_toyblocks on first use)
bash scripts/smolvla/train.sh toyblocks-all v5

# 4. Evaluate: 50 episodes, 1 env, plus a failure analysis
bash scripts/smolvla/eval.sh outputs/train/smolvla_toyblocks_v5/checkpoints/last
```

## What changed in the repository

| File | Change |
|---|---|
| `tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py` | Data-collection start positions moved to the evaluation's positions with a wider range (±6 cm), light intensity 2000–8500 and color temperature 2800–6800 K to cover the evaluation's lighting, name and color instructions sampled 50/50. |
| `datagen/state_machine/toy_blocks_collection_curobo.py` | New state machine: the long transit moves are planned with cuRobo `MotionGen` against the table and box walls; short vertical moves keep the IK controller. |
| `scripts/datagen/generate.py` | `--planner ik\|curobo` selects the state machine. |
| `scripts/rollout.py` | Pads per-env instruction tokens to equal length when envs get different instructions; with `ROLLOUT_DIAG=1` prints each object's final position per episode (used by `analyze_eval.py`). |
| `scripts/smolvla/` | Collection, dataset merge, base-model preparation, training, evaluation and failure-analysis scripts. |
| `my_specs/` | Coverage specs for `scripts/store.py verify`. |

## Data

| Dataset | Controller | Episodes | Frames |
|---|---|---|---|
| toyblocks-ik | scripted IK state machine | 116 | 281,300 |
| toyblocks-curobo-only | cuRobo transit moves | 194 | 328,116 |
| toyblocks-all | both | 310 | 609,416 |

All recordings are 60 Hz with wrist and front cameras (480×640), a 9-dim state and an 8-dim action.
Only episodes that pass the task's `toys_in_box` success term are recorded.

## Training recipe

- Start from `lerobot/smolvla_base` (revision `d9f33c94`) with the input/output features replaced to match
  the data (`prepare_base_model.py`); every version starts from this model so that results can be reproduced.
- The VLM is frozen and the action expert is trained (SmolVLA defaults).
- 30K steps, batch 32, lr 1e-4, 1K warmup steps with cosine decay; about 3 h on one 24 GB GPU.

## Results

Same recipe, different data. Research evaluations use 3 envs and 30 episodes (v3 and v3ik stopped early).

| Version | Data | Episodes | Success | Mean blocks in box |
|---|---|---|---|---|
| v3 | cuRobo 194 | 18 | 1 (6%) | 0.56 |
| v3ik | IK 116 | 24 | 2 (8%) | 0.96 |
| v5 | IK 116 + cuRobo 194 | 30 | 10 (33%) | 1.53 (se 0.22) |
| **v5, 1 env** | IK 116 + cuRobo 194 | 50 | **24 (48%)** | **2.02 (se 0.16)** |

95% confidence interval of the v5 1-env success rate: about 34–62%.

### Where v5 fails (50 episodes, 1 env)

- Outcome: 24 successes, 10 with 2/3 blocks in the box, 9 with 1/3, 7 with none.
- Green block: in the box 41 times, the most reliable.
- Blue block: dropped on the way to the box 16 times.
- Red block (usually the last one): never picked up in 19 episodes, the main failure.
  `analyze_eval.py` reads the positions one step before the episode ends, so in a successful episode the last
  block shows as "dropped by box" although it is in the box.
- Name and color instructions do about equally well (13/28 and 11/22).

### Known issue: 1 env vs 3 envs

The same v5 checkpoint scores lower with `--num_envs=3` (33%, 1.53 blocks) than with 1 env (48%, 2.02 blocks).
In the 3-env runs, env 0 succeeds about as often as a 1-env run (11/20 over two runs) while envs 1 and 2 succeed
far less (8/40). One candidate cause is lighting: every env spawns its own `DomeLight`, which lights the whole
stage, so with several envs the scene is brighter than in the 1-env data the policy was trained on. This is not
confirmed yet. Compare versions only under the same `num_envs`, and report 1-env results.
