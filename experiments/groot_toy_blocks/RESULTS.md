# Fine-Tuning GR00T N1.5 for Toy Blocks Collection on a Single Tesla T4: Final Report

Date: 2026-12-15

## Abstract

We fine-tuned the GR00T N1.5 vision-language-action model (3B parameters) on 198 scripted demonstrations of the
Toy Blocks Collection task and evaluated it in closed loop with the course evaluator. To fit the 15 GB memory of a
Tesla T4, the vision tower, the language model and the diffusion transformer were frozen and only the
action-head projector (518M parameters) was trained, for 2,000 steps at batch size 8. The resulting policy
succeeded in **0 of 7** evaluation episodes, while the team's ACT policy reached 200/200 on the same data
protocol. The policy consistently moved the arm to the storage box regardless of whether a block had been grasped,
and did not recover from failed grasps. A probe of the checkpoint showed that the predictions are dominated by the
joint state, are only weakly affected by the camera images, and are not affected by the language instruction.
We conclude that GR00T N1.5, in the configuration a T4 permits, requires disproportionate resources and is poorly
matched to this task, and we recommend submitting the ACT policy.

## 1. Objective

The goal was to determine whether a pretrained vision-language-action model, fine-tuned on the team's
demonstration data, can solve the Toy Blocks Collection task (`HCIS-ToyBlocksCollection-SingleArm-v0`): a Franka
Panda in Isaac Sim 5.1 must place a bridge, a cylinder and a triangle into a storage box within 60 s.

## 2. Experimental setup

### 2.1 Data

| Item | Value |
|---|---|
| Dataset | [`Eric-Hong/toyblocks-collection-act-v6`](https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6), revision `288aa9f` |
| Size | 198 scripted demonstrations, 450,450 frames at 60 fps, 2,275 frames per episode |
| Observations | front and wrist cameras, 8-D joint state (7 arm joints and the gripper) |
| Actions | 8-D absolute joint targets at 60 Hz |
| Instruction | The evaluator refers to the blocks by name or by color with equal probability; the dataset contains the name form only. Every odd-numbered episode was relabelled with the color form (99 episodes each) |
| Hold-out | episodes 196–197, for offline evaluation |
| Coverage check | All coverage specifications in `specs/` (block start areas, lighting, reference forms of the evaluator) are met; 376 warnings concern episodes whose blocks start outside the evaluator's ±3 cm area (the dataset uses ±5 cm) |

### 2.2 Model and training

| Item | Value |
|---|---|
| Base model | `nvidia/GR00T-N1.5-3B` via LeRobot 0.4.4 (`--policy.type=groot`) |
| Trained parameters | action-head projector, 518M of 2.4B; vision tower, language model and diffusion transformer frozen |
| Precision | fp16 (the T4, compute capability 7.5, supports neither bf16 nor FlashAttention 2; see `scripts/colab/groot_t4/`) |
| Schedule | 2,000 steps, batch size 8 (16,000 samples, 0.035 epoch), learning rate 1e-4 decaying to 1e-5 |
| Action chunk | 16 actions per inference |
| Hardware | one Tesla T4 (15 GB VRAM), 12 GB host RAM, 2 vCPU |

### 2.3 Evaluation

- **Closed loop:** `scripts/rollout.py` with `eval/toy_blocks_collection_eval.py` (60 s per episode, block positions
  ±3 cm, light intensity 2,500–8,000 and colour temperature 3,000–6,500 K, name and color instructions 50/50),
  seeds 42 and 0. Per-episode diagnostics (`ROLLOUT_DIAG=1`) record block lift, in-box status, gripper activity
  and a video.
- **Offline:** `bench_offline.py` on the held-out episodes: first-action joint error, gripper agreement, latency.
- **Probe:** `probe_policy.py` on dataset frames: action error at chunk steps 0, 7 and 15 compared with a
  baseline that holds the current joints, and the sensitivity of the predicted chunk to modified inputs.

## 3. Results

### 3.1 Training and offline evaluation

| Metric | Value |
|---|---|
| Training time | 84 min (1.73 s per step, median) |
| Peak memory | 14.4 GB VRAM, 10.1 GB host RAM |
| Training loss | 0.519 → 0.015 (minimum 0.008) |
| First-action joint L1 error (held-out) | 0.016 rad |
| Gripper agreement (held-out) | 1.00 |
| Inference latency | 200 ms per 16-action chunk (median; p90 203 ms) |

![Training loss](artifacts/train_v6_loss.png)

### 3.2 Closed-loop evaluation

| Seed | Episodes graded | Successes |
|---|---|---|
| 42 | 5 | 0 |
| 0 | 2 (the virtual machine was terminated during the third episode) | 0 |
| **Total** | **7** | **0** |

Per-episode diagnostics, seed 42:

| Episode | Instruction | Blocks lifted ≥ 5 cm | Blocks in box at end | Gripper sign changes | Observed behaviour |
|---|---|---|---|---|---|
| 0 | name | 0 | 0 | 3 | Closes on the bridge at 4 s; the bridge slips out, the arm nevertheless moves to the box and remains there for the rest of the episode |
| 1 | name | 0 | 0 | 3 | Same pattern as episode 0; at rest beside the box from about 4 s |
| 2 | color | 1 (green, 13.5 cm) | 1 | 7 | Places the bridge in the box at 11.25 s, consistent with the demonstrator's timing; knocks the cylinder off the table at about 16 s and remains above the box until the time limit; the triangle is never approached |
| 3 | color | 0 | 0 | 1 | Gripper closes once and never reopens; at rest beside the box from about 4 s |
| 4 | color | 0 | 0 | 1 | As episode 3; additionally tips the bridge over |

Both graded episodes of seed 0 show the same behaviour as episodes 3–4: no block is lifted, the gripper closes once,
and the arm is at rest beside the box from about 4 s.

![Episode 0, front camera, 0–24 s at 1 fps](artifacts/rollout_v6_s42_ep000_front_0-24s.png)

![Episode 2, front camera, 0–60 s at 0.5 fps](artifacts/rollout_v6_s42_ep002_front_0-60s.png)

In all seven episodes the arm reaches the storage box within 4–15 s and stays there until the time limit. The policy
reproduces the motion sequence of a demonstration (descend, close, lift, carry) whether or not the grasp succeeded;
once the gripper is closed on nothing above the box, the robot is in a state that never occurs in the data.

### 3.3 Probe of the checkpoint

| Check | Result | Interpretation |
|---|---|---|
| Rollout input path vs. dataset input path, same frame | 0.000 rad difference | The simulator supplies the policy with the same input as the dataset; the failure is not a preprocessing error |
| First-action error: model vs. hold baseline | 0.019 vs. 0.017 rad | The first-action metric does not distinguish the model from a policy that does not move |
| 15th-action error: model vs. hold baseline | 0.022 vs. 0.048 rad (held-out: 0.019) | Along a demonstration the model predicts the motion |
| 15th-action error at t = 0 / 5 / 10 s | 0.045 / 0.019 / 0.013 rad (hold: 0.058 / 0.041 / 0.045) | Prediction is weakest at the start of the task |
| Change of the predicted chunk: images blanked / images from t = 30 s | 0.11 / 0.20 rad (true chunk motion: 0.035 rad) | Visual input is used, but has a weaker influence than the state |
| Change of the predicted chunk: joint state from t = 30 s | 0.33 rad | The joint state dominates the prediction |
| Change of the predicted chunk: instruction swapped (name ↔ color) | 0.002 rad | The language instruction has no measurable effect |

## 4. Analysis

### 4.1 Failure mechanism

The failure is consistent with imitation learning without recovery data, amplified by the training configuration:

1. The scripted demonstrations never fail a grasp, so a slipped grasp leads to states outside the training
   distribution, from which the policy does not recover.
2. The prediction is dominated by the joint state. With the vision tower frozen at 224 px and only the projector
   trained, the policy cannot reliably determine from the images whether a block is held.
3. Each inference observes a single frame and produces 16 actions (0.27 s at 60 Hz), so the policy has no memory
   of task progress, such as which block is next. The ACT policy that solved the task predicts 100 actions (1.7 s)
   and applies temporal ensembling.

### 4.2 Resource requirements

| | GR00T N1.5 (this work) | ACT (team baseline) |
|---|---|---|
| Parameters, total / trained | 2.4B / 0.52B | ~0.05B / all |
| Samples seen in training | 16k (0.035 epoch) | 1.6M (200k steps × 8, ~3.5 epochs) |
| Training throughput on a T4 | 4–4.6 samples/s | not limiting |
| Training memory | 14.4 / 15 GB VRAM, 10.1 / 12 GB host RAM | — |
| Evaluation memory (Isaac Sim and policy) | 12.7 GB VRAM, 11.4 / 12 GB host RAM | — |
| Evaluation time | ~10.5 min per 60 s episode | — |
| Closed-loop success | 0 / 7 | 200 / 200 (public seeds) |

Training more than the projector (the diffusion transformer or the vision tower) requires about 46 GB of GPU memory
(`docs/lerobot_training.md`), three times the capacity of a T4. Training the projector alone to the number of
samples the ACT policy saw would take about 100 T4-hours. Evaluation is similarly constrained: Isaac Sim and the
policy together leave about 1 GB of host RAM, and ten episodes take about two hours.

### 4.3 Architectural fit

The task has a fixed goal: the instruction never changes what must be done, and the probe confirms that the policy
ignores it. The vision-language backbone therefore contributes little, yet accounts for most of the memory and
latency. The task instead requires precise grasps of small objects and a memory of task progress, for which a
frozen low-resolution vision encoder, single-frame input and a short action chunk are poorly suited.

### 4.4 Scope of the conclusion

The conclusion applies to GR00T N1.5 in the configuration a single T4 permits. It does not exclude that end-to-end
fine-tuning on a 48–80 GB GPU, with demonstrations that include recovery behaviour, would perform better; that
setting requires a substantially larger budget.

## 5. Problems observed

### A. Policy behaviour

1. The arm moves to the storage box within 4–15 s in every episode and remains there until the time limit.
2. Failed grasps are not recovered: the arm closes, lifts without the block and still moves to the box (episode 0).
3. Blocks are knocked over or off the table (cylinder in episode 2, bridge in episode 4).
4. Only the first block (the green bridge) was ever lifted; the cylinder and the triangle never were.
5. The instruction has no effect (0.002 rad) and the joint state outweighs the images (0.33 vs. 0.11–0.20 rad).
6. In some episodes the gripper closes once and never reopens (episodes 3–4).

### B. Evaluation method

1. The first-action error of the offline benchmark is not informative: with absolute joint targets at 60 Hz the
   first action is close to the current state, so a stationary policy scores 0.017 rad against the model's 0.019 rad.
   The offline errors reported for this run (0.016 rad) and for an earlier run on 14 of our own demonstrations
   (0.036 rad) therefore do not indicate task performance. The 15-step error relative to the hold baseline
   (`probe_policy.py`) should be used instead.
2. The diagnostic hand-to-block distance is measured from the `panda_hand` frame, about 10 cm above the fingertips;
   a value of about 0.10 m means the fingers reached the block.
3. One 60 s episode requires about 10.5 min on a T4, so an evaluation of 20 or more episodes takes several hours.

### C. Data

1. The dataset contains only the name form of the instruction, while the evaluator uses name and color forms equally;
   odd-numbered episodes were relabelled. The probe later showed that the instruction has no effect on the policy.
2. Block start positions span ±5 cm, wider than the evaluator's ±3 cm (376 coverage warnings); coverage of the
   evaluation area is complete.
3. The demonstrations have a fixed length, always succeed and contain no recovery from errors, so the states the
   policy reaches after its first mistake are not represented.

### D. Infrastructure (Google Colab, Tesla T4)

1. The Colab client lost its connection during a stage. Stages are now executed on the virtual machine with
   `nohup jupyter nbconvert` and monitored over SSH (`run_stage.sh`).
2. The virtual machine's inbound bandwidth was about 70 KB/s, which prevented uploading the repository and the
   checkpoint. Only missing commits are now transferred over SSH (`push_repo.sh`); the checkpoint is downloaded as a
   single SHA-256-verified stream (`sync_state.sh pull-ckpt`).
3. Saving the final checkpoint takes about 5 min with no GPU activity, which can be mistaken for an idle machine.
4. A new virtual machine compiles Isaac Sim's RTX shaders for about 26 min before the first episode. Standard output is
   buffered during this time, so progress is visible only in the Kit log.
5. `rollout.py` terminates with a segmentation fault (exit code −11) at Isaac Sim shutdown, after all episodes have
   been logged.
6. Host memory during evaluation peaks at 11.4 of 12 GB; an additional process can trigger the out-of-memory killer,
   as observed in an earlier session.
7. The checkpoint contains only the trainable parameters, because saving the full model with optimizer state exceeded
   host memory. Loading it requires the T4 patches in `scripts/colab/groot_t4/`.
8. The virtual machine was terminated 4 h 06 min after allocation, during the seed-0 evaluation. Evaluating one
   seed at a time and downloading results every 5 min preserved the two completed episodes.
9. The Hugging Face model repository was created public by default during the upload and was made private about
   20 min later. It was made public on 2026-12-16, together with this report.

## 6. Conclusion and recommendation

GR00T N1.5 fine-tuned on a single T4 did not solve the task (0/7). The limiting factors are the resources required
to train more than the action-head projector and the mismatch between the model's strengths (language and general
visual understanding) and the task's requirements (precise grasping, task-progress memory, recovery). We recommend
discontinuing the GR00T approach and submitting the team's ACT policy (checkpoint avg003, 200/200 on the public
seeds). If a pretrained vision-language-action baseline is required, π0.5 with only the action expert trained is
the remaining candidate; it requires at least an L4-class GPU.

## 7. Work performed

1. **GR00T N1.5 on a T4** (`scripts/colab/groot_t4/`, enabled with `GROOT_T4_PATCH=1`): SDPA in place of
   FlashAttention 2; fp16 in place of bf16, including the Eagle backbone and the autocast inside GrootPolicy; fp32
   sampling of the flow-matching timesteps; checkpoints with trainable parameters only, the frozen weights rebuilt
   from the base model at load time; model construction on the GPU (`GROOT_T4_LOAD_DEVICE=cuda`) so that it fits
   alongside Isaac Sim.
2. **Execution pipeline** (`scripts/colab/`, stage notebooks generated by `build_notebooks.py`): setup, data
   download, training, offline benchmark, closed-loop evaluation and probe, run in sequence by `pipeline.sh` and
   resumable on a new virtual machine.
3. **Training data** (`03_fetch`): download at a pinned revision, instruction relabelling, coverage verification
   against `specs/` with `scripts/store.py`.
4. **Training** (`04_train`): 2,000 steps at batch size 8, two episodes held out.
5. **Evaluation tools:** closed-loop evaluation per seed (`05_rollout`); per-episode diagnostics with video
   (`packages/simulator/src/simulator/utils/rollout_diag.py`, tested by `test_rollout_diag.py`); offline benchmark
   (`bench_offline.py`); checkpoint probe (`probe_policy.py`).
6. **Outputs:** this report; metrics, diagnostics and contact sheets in `artifacts/` (episode videos are not
   version-controlled); the trained weights with a model card (`hf_model_card_v6.md`) in the public Hugging Face
   repository [`freddyhh/groot-n1.5-toyblocks`](https://huggingface.co/freddyhh/groot-n1.5-toyblocks).

## Appendix: records

| File | Content |
|---|---|
| `artifacts/dataset_toyblocks-v6.json` | Dataset revision, size, relabelling, coverage result |
| `artifacts/store_toyblocks-v6/figures/` | Coverage figures |
| `artifacts/train_v6.json`, `train_v6_loss.{json,png}` | Training metrics and loss curve |
| `artifacts/offline_v6.json` | Offline benchmark |
| `artifacts/probe_v6.json` | Probe results |
| `artifacts/rollout_v6_s42.{json,jsonl}`, `rollout_v6_s0_partial.jsonl` | Closed-loop results and per-episode diagnostics |
| `artifacts/summary_v6.json` | Summary of all stages |
