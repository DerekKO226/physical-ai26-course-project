---
license: apache-2.0
base_model: nvidia/GR00T-N1.5-3B
datasets:
- Eric-Hong/toyblocks-collection-act-v6
tags:
- lerobot
- groot
- robotics
- isaac-sim
- franka
- toy-blocks
pipeline_tag: robotics
---

# GR00T N1.5 fine-tuned on Toy Blocks Collection (v6 data, Colab T4): a negative result

A negative result, published so the run can be inspected and compared. **It does not solve the task.**
Closed loop in the course evaluator (`eval/toy_blocks_collection_eval.py`, 60 s) it completed
**0 of 7 episodes** (seed 42: 0/5; seed 0: 0/2, then the free Colab VM was reclaimed). In every episode the arm is parked beside or above the storage box within 4–15 s and
stays there until the time-out. In one of them it first picked the green bridge and placed it in the
box (at 11 s, close to the scripted expert's timing), then knocked the blue cylinder off the table. Details and the full report:
`experiments/groot_toy_blocks/RESULTS.md` in the course project repository.

| | |
|---|---|
| Task | `HCIS-ToyBlocksCollection-SingleArm-v0` (Franka Panda, Isaac Sim 5.1): bridge, cylinder and triangle into the storage box |
| Base model | `nvidia/GR00T-N1.5-3B` through LeRobot 0.4.4 (`--policy.type=groot`) |
| Trained | action-head projector only (518M of 2.4B parameters); the vision tower, the LLM and the diffusion transformer are frozen (`tune_diffusion_model=false`) |
| Data | [`Eric-Hong/toyblocks-collection-act-v6`](https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6) @ `288aa9f`: 198 scripted demos, 450,450 frames, 60 fps. Every odd episode was relabelled with the color form of the instruction ("green object, blue object, red object"), because the evaluator uses the name and color forms 50/50. Episodes 196–197 were held out |
| Training | 2000 steps × batch 8 (0.035 epoch), lr 1e-4 decaying to 1e-5 (LeRobot GR00T defaults), fp16 on a Colab **T4** (no bf16 and no FlashAttention 2 on sm_75: T4 patches in `scripts/colab/groot_t4/`), 84 min, 14.4 GB VRAM peak. Loss 0.519 → 0.015 (min 0.008) |
| Offline (held-out ep. 196–197) | first-action joint L1 0.016 rad, gripper agreement 1.00, 200 ms per 16-action chunk on the T4. The first action is close to the current joint state, so this metric does not show whether the policy works (see the report) |
| Closed loop | **0 / 7** (seeds 42 and 0), ~10.5 min of wall time per 60 s episode on the T4 |
| Probe | same input as the dataset path (0.000 rad difference): not a bug. Swapping the joint state moves the predicted chunk by 0.33 rad, the images by 0.11–0.20 rad, the instruction by 0.002 rad: state-dominated, language ignored, no recovery from a missed grasp |

## Files

This checkpoint holds the **trainable parameters only** (2.6 GB). The frozen ones are rebuilt from
`nvidia/GR00T-N1.5-3B` when it is loaded: saving all 3B parameters plus the optimizer state was OOM-killed on
the 12 GB Colab VM. Loading it needs the T4 patches of that repository (`scripts/colab/groot_t4/` on
`PYTHONPATH`, `GROOT_T4_PATCH=1`), which also restore the frozen weights:

```bash
PYTHONPATH=scripts/colab/groot_t4 GROOT_T4_PATCH=1 GROOT_T4_LOAD_DEVICE=cuda \
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-groot \
  --policy_checkpoint_path=<this repo, downloaded> --device=cuda --enable_cameras --headless \
  --eval_rounds=5 --seed=42 --policy_action_horizon=16
```

`policy_preprocessor*` / `policy_postprocessor*` hold the state and action normalization of the dataset.
