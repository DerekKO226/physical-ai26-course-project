# ACT on Toy Blocks (branch `ACT-Eric`)

This branch shows what I did for the **ACT** track of our group project. It is for reference only and will not be merged into `main`.
The original course README is [COURSE_README.md](COURSE_README.md). Last updated 2026-12-10.

## Advanced Level: color matching (status 2026-12-17)

Three blocks, three boxes of different colors, one fixed instruction: put each block into the box of its own color. Demonstrations use 5 colors and always 3 different block colors (180 scripted episodes). 50 episodes per test, seed 42, same scenes for every model:

| Model | seen colors | 5 new colors | 2 blocks share a color | all 3 blocks one color |
|---|---|---|---|---|
| `act_cm_match_v1`: color matcher + ACT | 50/50 | 49/50 | 1/50 | 0/50 |
| **`act_cm_match_v2`: v1 + counterfactual targets in training** | **50/50** | **48/50** | **50/50** | **50/50** |
| `act_cm_plain_v1`: plain ACT (control) | running | running | running | running |

- v2 was designed after v1 failed on the same-color test, so its same-color results are not a blind test. A control for its 40k extra training steps (`act_cm_match_v1x`) is queued.
- Report draft in English (methods, results, failures, limitations; open items are marked `[TBD]`): [notes/act/report_draft.md](notes/act/report_draft.md)
- Per-episode logs: `notes/act/raw/advanced/rollouts/`; table: `python3 notes/act/raw/advanced/proposal_metrics.py notes/act/raw/advanced/rollouts/*_s42.jsonl`
- Code: task `packages/simulator/src/simulator/tasks/toy_blocks_color_matching/`, tests `eval/toy_blocks_color_matching_*_eval.py`, training `scripts/advanced/train_act_match.py`

The rest of this page is the Entry Level.

## 0. TL;DR

> **Note (2026-12-15):** the TA fixed the evaluation pipeline on 2026-12-14 (joint damping, per-episode seeding, re-render on reset; upstream PR #4). The final model act_v6 with temporal ensembling was re-measured with the fixed pipeline and still scores **200/200** on seeds 42 / 0 / 123 / 2026 (section 5.2). All other rollout numbers on this page (section 5.1, act_v4, replanning comparisons) were measured before the fixes and were not re-measured. Model weights: https://huggingface.co/Eric-Hong/act-toyblocks-entry

**The ACT model uses LeRobot's default settings throughout. Only the recorded demonstrations and the inference mode were changed. The final model, act_v6 with temporal ensembling, scores 200/200 on 4 evaluation seeds with 200 distinct initial conditions (95% CI [98.1%, 100%]).**
The evaluation file `eval/toy_blocks_collection_eval.py` is unmodified.

---

## 1. Pipeline

```
Record demos                     Train                         Evaluate
generate.py + state machine  →  lerobot-train (ACT defaults) →  rollout.py + course eval file
 (recording distribution and       200k steps                    temporal ensembling
  grasp behavior changed)
        ↑                                                             │
        └──── find failure causes (traces, diagnosis tool), redesign the next demo version ←┘
```

This is the evaluation feedback loop the project asks for. Each round: evaluate → find why it fails → change **one** factor in the demos → re-record → retrain → re-evaluate. v0 to v6 took 6 rounds.

## 2. Model (ACT, LeRobot defaults)

| Item | Setting |
|---|---|
| Input | wrist + front cameras (480×640), 9-D joint state (7 arm joints + 2 fingers) |
| Output | a chunk of 100 actions × 8-D (`chunk_size=100`, about 1.7 s at 60 Hz) |
| Image backbone | ResNet18 (ImageNet pretrained, not frozen) |
| Transformer | 4 encoder layers, 1 decoder layer, d_model 512, 8 heads, feedforward 3200 |
| CVAE | 32-D latent, 4-layer VAE encoder (training only; z = 0 at inference), `kl_weight=10` |
| Parameters | **51.6M** (about 34.2M at inference; the 17.4M VAE encoder is training only) |
| Training | lr 1e-5, batch 8, dropout 0.1, **200k steps** (about 3.55 epochs, final loss 0.027) |
| Inference | **temporal ensembling**: query the policy every step and average the overlapping predictions with weights `exp(-0.01·i)` (setting from the ACT paper) |

Hardware: RTX 5070 Ti 16 GB. 200k steps take about 7.2 hours.

## 3. Dataset

### 3.1 Final dataset v6 (used by act_v6)

| Dataset | Episodes | Recording seed |
|---|---|---|
| `toyblocks_v6_extra` | 150 | 2 (4 envs) |
| `toyblocks_v6_base` | 48 | 1 |
| **`toyblocks_v6_merged`** | **198 episodes, 450,450 frames (60 fps), 2.8 GB** | |

Datasets and checkpoints are not in git (`.gitignore`). Ask me if you want them: the dataset is 2.8 GB and the act_v6 checkpoint is 198 MB.

### 3.2 Recording range vs evaluation range

The course's default recording distribution differs from the evaluation distribution (an intentional distribution shift). **We moved the recording distribution onto the evaluation one:**

| Setting | Course default recording | **Our recording** | Evaluation |
|---|---|---|---|
| green (bridge) center | (3.25, 0.95) | (3.45, 0.82) | (3.45, 0.82) |
| blue (cylinder) center | (3.40, 0.80) | (3.33, 0.82) | (3.33, 0.82) |
| red (triangle) center | (3.50, 0.90) | (3.39, 0.72) | (3.39, 0.72) |
| Position range (x and y, per block) | ±5 cm | **±5 cm** (wider than eval on purpose, to hedge against the unpublished leaderboard settings) | ±3 cm |
| Light intensity / color temperature | 4500-5500 / 5300-5900 K | **2500-8000 / 3000-6500 K** | 2500-8000 / 3000-6500 K |
| Minimum block spacing | 8 cm | 8 cm | 8 cm |

- Of the 198 demos, only **15 (8%)** have **all three** blocks inside the eval ±3 cm range. Per block it is 34-39%.
- **None** of the 200 evaluation initial conditions matches a training demo. For the closest demo, at least one block is still 1.05 cm away (median 2.1 cm). So the evaluation measures **unseen combinations within the training distribution**, not out-of-distribution generalization.

### 3.3 How the demonstrations evolved (one factor per version)

| Version | Change to the demos | Why (problem seen in the previous evaluation) |
|---|---|---|
| v0 | Course default distribution (only the green grasp angle fixed, see §4) | Baseline |
| v1 | Recording distribution aligned with evaluation (§3.2), 47 episodes | v0 did not generalize to the eval positions at all |
| v2 | v1 plus 149 more episodes (196 total) | Tried to improve with more data; **it got worse** |
| v3b | Align above the block and descend slowly before grasping; add a random 0-3 cm offset to the approach target and correct it back (DART-style perturbation) | When the hand was 1-2 cm off, the policy never corrected it: the original demos were accurate from the start, so they never showed how to recover |
| v4 (v4short) | Descend all the way before closing the gripper; remove segments where the hand stands still | The v3b policy got stuck where the demos paused; blue was grasped too high and missed |
| **v6** | **Move the green grasp target 0.6 cm toward -x** | A tolerance test showed green fails half the time when off by +1.2 cm in x but always succeeds at -1.2 cm, and the policy happened to drift toward +x |

(v5 was only diagnosed, never recorded: a shallower descent was not more tolerant, so it was dropped.)

## 4. Code changes (vs the group's `main`)

| File | Change | Default behavior changed? |
|---|---|---|
| `packages/simulator/.../toy_blocks_collection_env_cfg.py` | Recording distribution: block centers and lighting as in §3.2 | **Yes** (recording distribution) |
| `packages/simulator/.../state_machine/toy_blocks_collection.py` | (1) green grasp angle 0.378 → π/2: the state machine itself goes from 62.5% to 100% success<br>(2) new constants: pre-grasp align/descent, DART perturbation, per-block grasp offsets, phase durations | (1) Yes; (2) new constants are **off by default**, turn them on with `--sm_const` |
| `packages/simulator/.../state_machine/overrides.py` (new) | `--sm_const NAME=VALUE` overrides module constants of the state machine | New feature |
| `scripts/datagen/generate.py` | Adds `--sm_const` | Same as before without it |
| `scripts/datagen/diagnose_state_machine.py` (new) | Runs the state machine without recording and measures success, grasp position, closing height and idle segments (used to tune demo designs) | New tool |
| `scripts/rollout.py` | New options: `--video_dir` (one mp4 per episode), `--trace_dir` (per-step hand/block positions and images), `--profile_steps` (timing breakdown), `--render_check`, `--rerender_on_reset`. The rollout log gets a `progress` field (which blocks ended in the box, lift height, idle time). Faster policy action queue (about 1.24× faster, identical actions) | Evaluation behaves as before without the new options |
| `packages/simulator/.../utils/rollout_log.py` | `write_episode` can write the `progress` field | `store.py compare` ignores it |
| `my_specs/*.ttl` | Data verification specs: object position (eval center ±3 cm) and lighting coverage | New files |
| `pyproject.toml` / `uv.lock` | torch from the CUDA 12.8 index | **Required for RTX 50 series (Blackwell)**: the PyPI cu126 wheel has no sm_120 kernels |
| Merged course commit `99327bf` | Re-render 5 times after reset (fixes the first inference of each round seeing the last frame of the previous round) | The group's `main` **has not merged it yet**; everyone should |

Nothing under `eval/` was changed. On this branch the course README was renamed to `COURSE_README.md`.

## 5. Results

### 5.1 Success rate per version (eval seed 42, 50 episodes)

| Model | Data | Training | Replan every 100 steps (default) | Every 50 steps | **Temporal ensembling** |
|---|---|---|---|---|---|
| act_v0 | v0, 50 eps | 100k | 0/50 | | |
| act_v1 | v1, 47 eps | 100k | 5/50 | 19/50 | 17/50 |
| act_v2 | v1+v2, 196 eps | 100k | | 3/50 | |
| act_v3b | v3b, 199 eps | 100k / 200k | | 7/50 / 14/50 | 23/50 / 30/50 |
| act_v4 | v4short, 197 eps | 200k | 10/50 | 32/50 | 40/50 |
| **act_v6** | **v6, 198 eps** | **200k** | | **43/50** | **50/50** |

![Success rate per version](notes/act/progress_1210/fig_success.png)

### 5.2 Final result: different eval seeds (temporal ensembling)

| Eval seed | act_v6, fixed pipeline (12-15) | act_v6, before fixes | act_v4, before fixes |
|---|---|---|---|
| 42 | 50/50 | 50/50 | 40/50 |
| 0 | 50/50 | 50/50 | 44/50 |
| 123 | 50/50 | 50/50 | 41/50 |
| 2026 | 50/50 | 50/50 | 42/50 |
| **Total** | **200/200** [98.1%, 100%] | 200/200 | 167/200 [77.7%, 88.0%] |

- The fixed pipeline (damping 10, seeding by seed and episode index only, rerender 5) does not change act_v6: still no failures. act_v4 was not re-measured.
- All 200 episodes have distinct initial positions. v6 vs v4 (both before fixes): two-sided Fisher p = 5.5e-11.
- act_v6 has no failures. In act_v4, 21 of 25 failures start with a missed green grasp.
- With the course's re-render fix (rerender 5), seeds 42 and 0 are still 100/100: the fix does not change the result.
- Demo video: [act_v6_te_seed42_ep001.mp4](notes/act/progress_1210/act_v6_te_seed42_ep001.mp4) (left: wrist camera, right: front camera). Successful episodes take about 35 s (median); the eval limit is 60 s.

## 6. Key findings (usable for the report's Discussion)

1. **Align the recording distribution with the evaluation distribution**: v0 0% → v1 10%. Their training losses are almost the same (0.026 vs 0.029), so **loss cannot tell you this**. Data coverage analysis (`scripts/store.py verify`) can, and before training.
2. **Replan more often**: by default the policy looks at the image only every 100 steps (1.7 s), so small grasp errors cannot be corrected. Replanning every 50 steps or temporal ensembling raises 10% to 34-38%. In the end temporal ensembling is clearly best (act_v6 50/50 vs 43/50 every 50 steps, p = 3.4e-4).
3. **Almost all failures are first-grasp misses**: blocks are rarely dropped after lifting. The problem is the hand position and height at the moment the gripper closes.
4. **The policy copies bad habits from the demos**: when a demo pauses for about 1 s somewhere, the policy gets stuck there; when the demo closes the gripper too high, the policy misses. Removing the pauses eliminated getting stuck.
5. **Grasp tolerance is directional**: green fails half the time at +1.2 cm in x and never at -1.2 cm. Moving the demo grasp point 0.6 cm toward -x took the success rate from 80% to 100%.
6. **More data does not always help**: adding 149 episodes to v1 (making v2) dropped success from 40% to 6%, because the demo design itself was flawed and more data only amplified it.
7. **Change the seed for new test cases**: rerunning the same seed mostly reproduces the same initial conditions (46/50), so those runs cannot be pooled as new samples.
8. **Single episodes are not reproducible** (rendering is nondeterministic): compare settings only by success rate and confidence interval (about ±13% for 50 episodes).

## 7. Evaluation setup (please align when comparing within the group)

- Eval file: `eval/toy_blocks_collection_eval.py` (unmodified), 60 s episode limit.
- Recording and evaluation both run at **60 Hz** (`step_dt = 1/60`, dataset `fps = 60`). Both update the cameras at 30 Hz (a new image every 2 steps). They match, so **there is no FPS mismatch**.
- The rollout is **synchronous**: the next step waits for inference. Slow inference only makes evaluation take longer and does not change the result (temporal ensembling actually runs at about 10 steps/s).
- `--num_envs 4`. A different `--num_envs` gives a different sequence of initial conditions for the same seed.
- Use rerender 5 (the default after course commit `99327bf`).

## 8. How to reproduce

Run from the repo root. Recording and evaluation need an environment that can run Isaac Sim (we use the Windows simulator environment; `--headless` crashes on Windows, so keep the GUI). Training uses the normal `uv` environment.

**1. Record the v6 demos** (about 2 min per episode with 4 envs, about 6.5 hours for 198 episodes)

```bash
SM='--sm_const _PREGRASP_ALIGN_STEPS=30 --sm_const _PREGRASP_DESCENT_STEPS=70 --sm_const _PREGRASP_PERTURB_MAX_M=0.03'
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder \
  --num_demos 152 --lerobot_dataset_repo_id local/toyblocks_v6_extra --seed 2 $SM \
  --sm_const "_PHASE_DURATIONS_PER_OBJECT=(190,60,30,100,200,50,30)" \
  --sm_const "_GRASP_XY_OFFSET_PER_OBJECT={'green_block': (-0.011, -0.01), 'blue_block': (-0.04, 0.015), 'red_block': (0.0, 0.0)}"
# Then record again with --num_demos 48 --lerobot_dataset_repo_id local/toyblocks_v6_base --seed 1 (other arguments the same)
```

Episodes where the state machine fails are discarded automatically, so slightly fewer than `--num_demos` may be saved.

**2. Merge the datasets** (do not pass `--root`, or every source is read from the same path)

```bash
HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/toyblocks_v6_merged \
  --operation.type merge --operation.repo_ids "['local/toyblocks_v6_extra', 'local/toyblocks_v6_base']"
```

**3. Train** (about 7.2 hours on an RTX 5070 Ti)

```bash
uv run lerobot-train --dataset.repo_id=local/toyblocks_v6_merged --dataset.root=datasets/local/toyblocks_v6_merged \
  --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v6 --job_name=act_v6 \
  --steps=200000 --wandb.enable=false --policy.push_to_hub=false
```

**4. Enable temporal ensembling**: copy the checkpoint and change two fields in `config.json`.

```bash
mkdir -p outputs/train/act_v6_te
cp -r outputs/train/act_v6/checkpoints/last/pretrained_model outputs/train/act_v6_te/
python3 - <<'PY'
import json; p = "outputs/train/act_v6_te/pretrained_model/config.json"
c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
PY
```

**5. Evaluate** (about 40-60 min for 50 episodes with 4 envs)

```bash
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model --device=cuda --enable_cameras \
  --num_envs 4 --eval_rounds=50 --seed 42 --step_hz 0
```

- With temporal ensembling, **do not** pass `--policy_action_horizon`. To test replanning every 50 steps, use the original checkpoint with `--policy_action_horizon=50`.
- Add `--video_dir=<folder>` to record videos.

## 9. Where things are

| Location | Contents |
|---|---|
| [notes/act/experiment_log.md](notes/act/experiment_log.md) | Full experiment log (settings, numbers and log paths for every experiment; in Chinese). Starts with a map to the report chapters |
| [notes/act/progress_1210/](notes/act/progress_1210/) | Progress report for the 12-10 group meeting (md / pdf), success-rate figure, demo video |
| [notes/act/literature.md](notes/act/literature.md) | Literature notes |
| [notes/act/HANDOFF.md](notes/act/HANDOFF.md) | Handoff notes for the AI agent (local paths and operational details) |
| `notes/act/raw/` | Raw data: `rollout/` (all eval logs and background job scripts), `diagnose/` (state machine diagnosis), `trace/` (per-step analysis and figures), `record/` (recording checks), `verify/`, `train/` |
| [notes/act/windows/](notes/act/windows/) | Environment setup for running Isaac Sim on Windows |
| [COURSE_README.md](COURSE_README.md) | Original course README |
