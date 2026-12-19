# TAICA 2026 FW Physical-ai Course Final Project

**Group**: Group 4

| Name | Student ID |
| --- | --- |
| 葛岱岩 | 513557012 |
| 陳柏夆 | 315551049 |
| 簡惟捷 | 110654013 |
| 李安之 | 315551115 |
| 陳昱綾 | 315551080 |
| 黃銘宇 | 315551036 |
| 向子聰 | 315551002 |

**Entry Level Technical Report: Toy Blocks Collection with ACT**

> **Summary.** We solve `HCIS-ToyBlocksCollection-SingleArm-v0` with an Action Chunking Transformer (ACT) trained on 198 state-machine demonstrations. Six rounds of evaluation feedback moved the success rate from 0/50 to 50/50. Each round evaluated the policy, diagnosed the failures and changed one factor of the demonstrations or of the inference setting. On the corrected course simulator (`main` `60e3e6e`), our two best checkpoints both succeed in **250/250** paired episodes: 150 on the official evaluation (±3 cm) and 100 on a harder ±5 cm variant (Wilson 95% CI 98.5–100%). We report them as tied. The body of this report follows the act_v6 pipeline.

---

## 1. Task Description *(Entry Level)*

**Task.** A Franka Panda arm in the simulated NYCU AI & Interaction classroom must pick up three blocks and place them into a storage box within 60 s. The blocks are a green bridge, a blue cylinder and a red triangle. An episode succeeds only when all three blocks are inside the box footprint (0.296 × 0.209 m, shrunk by 1 cm per side) and 0–11 cm above the box bottom. One or two blocks in the box counts as a failure. On every reset, the evaluation file `eval/toy_blocks_collection_eval.py` places each block uniformly within ±3 cm of its nominal centre (blocks at least 8 cm apart). It also samples the light intensity (2500–8000) and colour temperature (3000–6500 K), and words the task text by name or by colour.

**Policy interface (rollout contract).**
- Inputs: two RGB cameras, front and wrist (480 × 640), and the 9-D joint state (7 arm joints and 2 fingers).
- Output: an 8-D absolute joint-position target, where index 7 is the gripper (< 0 closes).
- Control: everything runs at 60 Hz.

ACT ignores the task text, so it is not language-conditioned.

**Recording vs. evaluation distribution.** The course's default recording configuration differs on purpose from the evaluation configuration (Table 1). The green block's recording centre is about 20 cm from its evaluation centre, and the default lighting range covers only a small corner of the evaluated range. Data recorded with the defaults therefore barely overlaps the test conditions. Our first iteration (Section 4.1) shows the consequence.

*Table 1. Default recording vs. evaluation settings (env frame, metres).*

| Setting | Course default recording | Evaluation | **Our recording (v1–v6)** |
|---|---|---|---|
| green / blue / red centre | (3.25, 0.95) / (3.40, 0.80) / (3.50, 0.90) | (3.45, 0.82) / (3.33, 0.82) / (3.39, 0.72) | = evaluation centres |
| Placement range | ±5 cm | ±3 cm | **±5 cm** (wider than eval, to hedge against the private test set) |
| Light intensity / colour temp. | 4500–5500 / 5300–5900 K | 2500–8000 / 3000–6500 K | = evaluation |

**Model choice.** Group 4 explored several policy families in parallel (ACT, Diffusion Policy, GR00T and SmolVLA), and each line collected its own data and trained its own models. ACT gave the best success rate on this task, so this report presents ACT as our solution. Section 6 compares the families.

## 2. Data Collection *(Entry Level)*

**Sources.** All demonstrations come from the provided scripted state machine (`scripts/datagen/generate.py`) with the LeRobot recorder:

| Method | Final dataset (v6) | All recordings over six versions |
|---|---|---|
| State machine | **198 episodes (100%)**, 450,450 frames, 60 fps, 2,275 frames per episode | ≈ 840 episodes (v0 50, v1 47, v2 +149, v3b 199, v4 197, v6 198) |
| Keyboard teleoperation | 0 (0%) | 0 |
| Self-implemented method | 0 (0%): we modified the provided state machine instead (below) | 0 |

v6 was recorded in two runs: 150 episodes with seed 2 and 4 parallel envs, and 48 with seed 1. Failed attempts are discarded automatically, and the two runs are merged with `lerobot-edit-dataset`. Recording took about 6.5 h on an RTX 5070 Ti.

**Changes to the state machine.** We changed the state machine through constants that `--sm_const NAME=VALUE` can override, so each change is reproducible from the command line. Every change was motivated by a measured failure (Section 4.2), and each was validated first with a diagnosis tool (`scripts/datagen/diagnose_state_machine.py`) that runs the state machine without recording:

1. **Green grasp yaw 0.378 → π/2 rad.** The original yaw made the fingers hit the bridge's corner and push it away. With the fix, the state-machine success rate on 32 fixed-seed episodes rose from 20/32 to 32/32, and the yaw is insensitive to the ±0.15 rad jitter.
2. **Align-and-descend with perturbation (v3b).** The hand first aligns 30 steps above the block, then descends for 70 steps. A random offset of up to 3 cm is added to the approach target and then corrected, in the style of DART [Laskey et al., 2017]. Without this, the policy never saw how to recover from a 1–2 cm positioning error.
3. **No idle segments (v4).** The hover phase was shortened from 250 to 190 steps and move-above-box from 250 to 200, so the hand no longer waits after it reaches a target. Pauses in the demonstrations were copied by the policy as "stalls". The phase durations are (190, 60, 30, 100, 200, 50, 30) steps per block.
4. **Green grasp target shifted 0.6 cm toward −x (v6).** A grasp-tolerance test found that the green block fails half the time when the hand is +1.2 cm off in x, but never at −1.2 cm (Section 4.2).

**Visualisation.** Figure 1 shows the start positions of all 198 v6 demonstrations against the evaluation area. Figure 2 shows frames of one recorded episode. Figure 3 shows the same episode in the official LeRobot dataset visualizer (Hugging Face Space `lerobot/visualize_dataset`).

![Figure 1](figures/fig_ranges.png)
*Figure 1. Placement ranges. Dotted boxes: course default recording area. Dashed boxes: our recording area (evaluation centre ±5 cm). Shaded: official evaluation area (±3 cm). Dots: block positions at frame 0 of the 198 v6 demonstrations. ×: initial positions of the 150 official-evaluation episodes (seeds 42, 31415, 27182).*

![Figure 2](figures/fig_dataset_frames.png)
*Figure 2. Episode 0 of the v6 dataset (front and wrist cameras), extracted from the published LeRobot dataset.*

![Figure 3a](figures/wrist_front.png)
![Figure 3b](figures/actions_observations.png)
*Figure 3. Episode 0 of `Eric-Hong/toyblocks-collection-act-v6` in the LeRobot dataset visualizer. (a) Synchronised wrist and front camera streams at t ≈ 8 s, just after the green bridge is grasped. (b) Action and joint-state curves over the 37.9 s episode; the vertical line marks the frame shown in (a), and six of the dimensions are displayed. The dashed square wave in the action panel is the gripper command (dim 7, ±1), which closes (−1) and reopens (+1) once per block: three cycles in all. The other action dimensions track the corresponding joint positions, as expected for absolute joint-position targets.*

## 3. Policy Training *(Entry Level)*

### 3.1 Model Architecture

We use LeRobot's ACT (v0.4.4) with its default architecture (Table 2).
- **Images:** each camera image is encoded by an ImageNet-pretrained ResNet-18, and the resulting feature-map tokens are fused with the joint-state token in a Transformer encoder–decoder.
- **Action chunk:** the decoder predicts a chunk of 100 future actions (1.67 s at 60 Hz).
- **CVAE:** during training, a 4-layer CVAE encoder compresses the ground-truth chunk into a 32-D style latent z. At inference z = 0, so the policy is deterministic.

The network has 51.6 M parameters. About 34.2 M are used at inference, because the 17.4 M CVAE encoder is used only for training.

*Table 2. ACT configuration (from the checkpoint's `config.json` / `train_config.json`).*

| Item | Value |
|---|---|
| Inputs | front + wrist RGB 480 × 640, 9-D state; MEAN_STD normalisation |
| Backbone | ResNet-18 (ImageNet), fine-tuned, lr 1e-5 |
| Transformer | d_model 512, 8 heads, FFN 3200, 4 encoder / 1 decoder layers, dropout 0.1 |
| CVAE | latent 32-D, 4-layer encoder, KL weight 10 |
| Output | chunk 100 × 8-D actions |
| **Inference** | **temporal ensembling**: query every step (`n_action_steps = 1`), average all overlapping predictions with weights exp(−k·i), k = 0.01 |

**Inference mode.** We changed the inference mode, not the architecture. With the default setting, the policy executes all 100 predicted actions open loop, so it looks at the camera only every 1.67 s and cannot correct a small grasp error. Section 4.2 (Figure 5) compares re-planning every 100 steps, every 50 steps, and temporal ensembling [Zhao et al., 2023].

### 3.2 Training Procedure

We train from scratch on the merged v6 dataset with `lerobot-train`:

| Hyper-parameter | Value | Reason |
|---|---|---|
| Steps | 200,000 (≈ 3.55 epochs) | 100k was enough for the 47-episode v1, but with ~200 episodes 100k gave only ~1.5 epochs; going from 100k to 200k improved act_v3b from 23/50 to 30/50 (temporal ensembling) |
| Batch size | 8 | LeRobot default; 16 GB GPU |
| Optimiser | AdamW, lr 1e-5 (backbone 1e-5), weight decay 1e-4, grad-clip 10, no scheduler | LeRobot ACT defaults |
| Loss | L1 on the action chunk + 10 × KL | ACT default |
| Augmentation | none | colour jitter on act_v1 gave no improvement, even under dim light |
| Seed | 1000 | |
| Hardware / time | RTX 5070 Ti 16 GB, ≈ 7.2 h | |

Figure 4 shows the full training curves of act_v6 (200k steps) and of two earlier versions trained with the same recipe for 100k steps. All three converge smoothly to almost the same value: 0.026 for v0, 0.029 for v1 and 0.027 for v6. Yet their success rates differ widely: with open-loop execution v0 succeeds in 0/50 episodes and v1 in 5/50 (Section 4.1), and with temporal ensembling v1 reaches 17/50 while act_v6 reaches 50/50 (same seed, Figure 7). **The training loss therefore cannot tell a good dataset from a useless one; the coverage check can.**

![Figure 4](figures/fig_loss_v0_v1_v6.png)
*Figure 4. Training loss of act_v0, act_v1 (100k steps each) and act_v6 (200k steps), logged every 200 steps.*

**(Optional) A complementary training path: checkpoint averaging.** Jackson re-recorded 200 episodes with the v6 recipe and retrained ACT from scratch (seed 42, 200k steps, same hyper-parameters). He then exported **avg003**, a weighted average of the 180k, 190k and 200k checkpoints (weights 0.2 / 0.3 / 0.5), with temporal-ensembling coefficient k = 0.003. The candidates were selected on a separate 20-episode development seed (73517). They were ranked by success first, then by the median completion time of successful episodes: 34.50 s for avg003 against 34.68 s for the single 200k checkpoint with k = 0.01. Weight averaging alone did not shorten the time; the speed-up appeared only with the lower k. In our paired evaluation on the corrected simulator (Section 4.2), avg003 and act_v6 cannot be separated, either by success or by completion time (median 36.98 s vs. 37.00 s).

## 4. Experimental Results *(Entry Level)*

### 4.1 Data Quality Analysis

**Selected axes and specs.** We check two generalisation axes from STAR-Gen [Gao et al., 2026] with the repository's ontology-based verifier (`scripts/store.py`). Specs are in `report/specs/`.

| Axis | Spec (base) | Rationale |
|---|---|---|
| Object Poses (VB-POSE) | per block: evaluation centre ±3 cm, **2 × 2 cells (3 cm), ≥ 1 episode per cell** | The area matches what the evaluation will sample. The grid is coarse on purpose: with ±5 cm recording, only (6/10)² ≈ 36% of episodes land inside ±3 cm per block, so a 47-episode dataset gives about 17 episodes per block, and finer cells would show sampling noise rather than real gaps. |
| Image Augmentations (V-AUG) | intensity 2500–8000, temperature 3000–6500 K, **3 × 3 cells, ≥ 2 per cell** | Same range as the evaluation, with at least two samples for every combination of dark/bright and warm/cold. |
| Object Properties (S-PROP) | not checked | ACT does not read the task text, so colour or name wording cannot change its behaviour. |

We also added a **strict** variant: 6 × 6 cells of 1 cm with ≥ 2 episodes for the poses, and 5 × 5 cells with ≥ 5 for the lighting. It measures how densely the evaluation area is covered rather than only whether it is covered.

**Verification results across iterations.** Table 3 and Figure 5 show how the check guided the data collection.

*Table 3. Verification (`store.py verify`) and rollout comparison (`store.py compare`).*

| Dataset | Object Poses (cells met per block) | Lighting | Spec result | Rollout runs inside coverage | Success inside / outside |
|---|---|---|---|---|---|
| v0 (course default, 50 eps) | 0/4, 0/4, 0/4 | 1/9 | **NOT met** | poses 0/50, lighting 4/50 | 0/0 / 0/50 |
| v1 (eval-centred, 47 eps) | 4/4, 4/4, 4/4 | 9/9 | met | 50/50 | 5/50 / – |
| **v6 (final, 198 eps)** | 4/4, 4/4, 4/4 | 9/9 | **met** | 150/150 (official) | **150/150** / – |
| v6, strict spec | 22/36, 19/36, 22/36 (green, blue, red) | 25/25 | NOT met | 29/150 (official) | 29/29 / 121/121 |
| v6 vs. harder ±5 cm eval (base spec) | – | – | – | 6/100 | 6/6 / 94/94 |

![Figure 5](figures/fig_coverage_v0_v1_v6.png)
*Figure 5. Coverage heatmaps produced by `store.py verify` (pink = below the requirement, green = met). v0 has no episode inside the evaluation area and covers 1/9 lighting cells. From v1 on, every cell is met.*

**Observations.**
1. **The check found v0's problem before training.** The verifier reported 0 of 12 position cells covered. The `compare` report then listed exactly where to record next; for example, 17 rollouts started in the blue cell (3.315, 0.805) and all 17 failed. We moved the recording centres to the evaluation centres (v1), and coverage became complete.
2. **Coverage is necessary but not sufficient.** v1 met both specs and covered all 50 rollouts, yet it succeeded in only 5/50. The remaining failures were not a data-coverage problem but a behaviour problem (inference mode and demonstration design, Section 4.2). The check marks where data is missing; it does not explain why covered episodes fail.
3. **Fine-grained gaps did not matter for v6.** Under the strict spec, v6 covers only 19–22 of 36 one-centimetre cells, and 121 of the 150 official runs start in at least one uncovered cell. All of them still succeed (Figure 6). Even on the harder ±5 cm evaluation, where 94/100 runs leave the ±3 cm spec area, act_v6 succeeds 100/100; these runs remain inside our ±5 cm recording range. Within this range, the policy interpolates between neighbouring demonstrations at the centimetre scale. None of the 200 earlier evaluation layouts matches a demonstration: the closest demonstration differs by at least 1.05 cm for at least one block (median 2.1 cm).
4. **Is the data sufficient?** For the official evaluation distribution, yes: no failures in 250 paired episodes. We kept the ±5 cm recording range instead of narrowing it to ±3 cm, because the private leaderboard configuration is unknown. A further data iteration should target positions beyond ±5 cm. Jackson's corner re-recording, with 29 extra episodes at ±6.5 cm, raised a ±6.5 cm stress test from 35/40 to 39/40.

![Figure 6](figures/fig_coverage_v6_strict.png)
*Figure 6. v6 under the strict spec: several 1 cm cells hold fewer than 2 episodes, but lighting is dense (25/25 cells with ≥ 5).*

### 4.2 Quantitative and Qualitative Results

**Evaluation-feedback iterations.** Each version changed one factor, chosen from the previous round's failure analysis (Figure 7). These runs used the pre-fix simulator. Each has 50 episodes on seed 42, and a 50-episode success rate has a 95% CI of about ±13 points.

| Version | Change | Failure observed in the previous round → fix |
|---|---|---|
| v0 → v1 | recording centred on the evaluation area | v0: 0/50, no coverage (Section 4.1) |
| v1 inference | re-plan every 50 steps or temporal ensembling | v1: 5/50 with open-loop 100-step chunks; grasp errors never corrected → 17–19/50 |
| v2 | +149 episodes of the v1 design (196 total) | worse (3/50): the policy imitated the demonstration's high gripper-close height more faithfully, and that height only works when the hand is perfectly centred. More data amplified a flaw in the demonstration design. |
| v3b | align-and-descend with up to 3 cm perturbation | first green grasp became accurate (0.4 cm median xy error), but the policy stalled where the demonstrations paused: 30/50 with temporal ensembling (200k steps) |
| v4 | descend fully before closing; remove idle segments | stalls disappeared and the blue block was solved: **40/50**; all 10 failures were green misses |
| v6 | green grasp target −0.6 cm in x | tolerance test: +x errors fail and −x errors do not; the act_v4 policy drifted +0.3 to +0.8 cm → **50/50** |

![Figure 7](figures/fig_iteration.png)
*Figure 7. Success per dataset version and inference mode (Eric's log; seed 42, 50 episodes, before course fix #4). act_v3b is shown at 200k steps.*

**Inference ablation.** Re-planning more often was the largest single improvement. With the same act_v1 checkpoint, success went from 5/50 (re-plan every 100 steps) to 19/50 (every 50) and 17/50 (temporal ensembling); the CIs of the 10% and 34–38% results do not overlap. With act_v6, temporal ensembling beats re-planning every 50 steps: 50/50 vs. 43/50, Fisher p = 3.4 × 10⁻⁴. Re-planning every 25 steps collapsed to 0/50 on act_v1. The cause is still unexplained: our first hypothesis, that the demonstrations contain long pauses, was ruled out by measuring joint velocities in the data.

**Final evaluation on the corrected simulator.** The course fix (#4) aligned joint damping between recording and rollout, re-renders five times after each reset, and made initial scenes depend only on seed and episode index. It invalidated all earlier rollout numbers. We therefore re-evaluated the group's three ACT checkpoints on `main` `60e3e6e` with an identical, paired protocol:
- **Command:** `scripts/rollout.py --policy_type=lerobot-act --num_envs 4 --eval_rounds 50 --seed <s> --enable_cameras --headless`.
- **Settings:** each checkpoint uses its own inference settings from `config.json`; no tracked file was modified.
- **Integrity checks:** checkpoint SHA-256s were checked before and after every run.
- **Pairing:** for a given seed, all three models faced identical block positions, lighting and instructions (maximum position difference 0.000 mm).

| | Official eval (`eval/toy_blocks_collection_eval.py`) | Harder eval (only the placement range changed to ±5 cm) |
|---|---|---|
| Seeds × episodes | 42, 31415, 27182 × 50 | 16180, 14142 × 50 |
| Success criterion | all 3 blocks in the box at the same time, within 60 s | same |

*Table 4. Success on `main` `60e3e6e` (N = 250 per model).*

| Checkpoint | Official (±3 cm) | Harder (±5 cm) | Total | Wilson 95% CI |
|---|---:|---:|---:|---:|
| **act_v6** (Eric; k = 0.01) | **150/150** | **100/100** | **250/250** | 98.5–100% |
| **avg003** (Jackson; k = 0.003) | **150/150** | **100/100** | **250/250** | 98.5–100% |
| v2b (ajcc3623; 175 eps, 60k steps, 100-step open loop) | 119/150 | 69/100 | 188/250 (75.2%) | 69.5–80.1% |

![Figure 8](figures/fig_final_seeds.png)
*Figure 8. Successes per seed for the three ACT checkpoints (paired initial conditions).*

**Paired comparisons** used the McNemar exact test with Bonferroni correction, so p < 0.017 counts as significant.
- **act_v6 vs. avg003:** they never disagree (0/0 discordant pairs, p = 1), so we report them as tied.
- **act_v6 vs. avg003, completion time:** we re-ran both models on the three official seeds with a rollout script that also logs when each block first enters the box (`ACT-Eric` branch, which contains fix #4). Every episode faced the same scene as in Table 4 (0.000 mm position difference, identical lighting and instructions) and had the same outcome. The completion time of an episode is when its last block enters the box. Table 5 shows that the two models are still tied: in the 150 paired episodes act_v6 is faster in 82 and slower in 64 (4 ties), sign test p = 0.16, and the median paired difference is −0.07 s (IQR −0.22 to +0.16 s). Both models finish all 150 episodes within a 1.4 s window (36.3–37.6 s). Every one of the 198 v6 demonstrations lasts exactly 37.92 s, so both policies reproduce the scripted expert's fixed schedule, and completion time cannot separate policies trained on the same expert.

*Table 5. Completion time of successful episodes, official evaluation (seeds 42, 31415, 27182 × 50).*

| Checkpoint | Successes | Median | P95 | Range | Bridge / cylinder / triangle in box (median) |
|---|---:|---:|---:|---:|---|
| act_v6 (k = 0.01) | 150/150 | 37.00 s | 37.46 s | 36.25–37.63 s | 12.00 / 24.60 / 37.00 s |
| avg003 (k = 0.003) | 150/150 | 36.98 s | 37.44 s | 36.33–37.62 s | 11.88 / 24.42 / 36.98 s |
- **v2b vs. either model:** each beats v2b in 31 + 31 episodes where v2b fails, with no reverse case (p = 9.3 × 10⁻¹⁰ in each evaluation).

v2b's self-reported 90/90 on its own branch was measured before the damping fix. Most of the drop comes from its open-loop inference: the same weights with temporal ensembling reach 88/100 on the harder evaluation (see the failure analysis below). The official evaluation was not re-run with ensembling.

**Failure analysis (v2b).** We related every v2b failure to the scene factors, using AUC with a permutation test. The failures depend on the green block's y position (away from the robot): AUC 0.68 (p = 0.003) on the official evaluation and 0.84 (p = 0.0002) on the harder one. Lighting shows no relation (AUC 0.43–0.57) and neither does block spacing (AUC 0.48–0.54). In the harder evaluation, 22 of the 29 episodes with the green block more than +3 cm away fail, against 9 of the other 71 (13%; Fisher p < 0.001; Figure 9a). The same scenes succeed with act_v6 and avg003, so the scenes are physically reachable.

**Test of the open-loop hypothesis.** Our hypothesis was that open-loop 100-step chunks cannot correct the far green grasp, as in the act_v1 ablation (Figure 7). To test it, we changed only the inference setting of the v2b checkpoint (`n_action_steps` 100 → 1, `temporal_ensemble_coeff` 0.01, the act_v6 setting; same weights, SHA-256 checked) and re-ran the harder evaluation on `main` `60e3e6e` with the same seeds. All 100 scenes matched the original run exactly, so the comparison is paired (Figure 9b):
- **Overall:** 69/100 → **88/100**; ensembling fixes 27 episodes and breaks 8 (McNemar exact p = 0.0019).
- **Green block more than +3 cm away:** failures fall from 22/29 to **3/29** (20 fixed, 1 broken; p = 2.1 × 10⁻⁵).
- **All other scenes:** failures stay at 9/71 (7 fixed, 7 broken; p = 1).

With ensembling, the far-green effect disappears (3/29 vs. 9/71 failures, Fisher p = 1). The hypothesis therefore holds: the far-green failures came from open-loop execution, not from missing data. The remaining 12 failures are not tied to the green block's position, and act_v6 still beats v2b with ensembling (12 vs. 0 discordant pairs, McNemar p = 4.9 × 10⁻⁴). Note that v2b's own branch had found ensembling harmful (42/90), but that was measured before fix #4.

![Figure 9a](figures/fig_v2b_green_y.png)
*Figure 9a. v2b failure rate vs. the green block's y offset (both evaluations, 250 episodes).*

![Figure 9b](figures/fig_v2b_te_green_y.png)
*Figure 9b. Harder evaluation only (100 paired episodes): v2b as released (100-step open loop) vs. the same weights with temporal ensembling (k = 0.01).*

**Qualitative rollout.** Figure 10 shows a successful act_v6 episode on the corrected simulator. The policy picks the bridge, the cylinder and the triangle in the demonstrated order, and they enter the box at 11.9 s, 24.5 s and 37.1 s. The other two episodes of the same run (3/3 succeeded) finish at 36.8 s and 37.0 s. Successful episodes take a median of 37.0 s, out of the 60 s limit (Table 5). Across all six versions, almost every failure was a missed first grasp; blocks were rarely dropped after lift-off.

![Figure 10](figures/fig_rollout_frames.png)
*Figure 10. act_v6 with temporal ensembling on the corrected simulator (course fix #4), official evaluation, seed 42, `--num_envs 1`, episode 1 (front and wrist cameras). Recorded with the `--video_dir` option of the `ACT-Eric` rollout script; the clips and log are in `report/incoming/3/`.*

### 4.3 Faster Execution: Time-Compressed Action Targets (m1360)

m1360 shortens episodes without new demonstrations and without changes to the model, the inference mode or the simulator. Only the action targets used during fine-tuning differ from avg003 and edges (Table 6). Code, per-episode results and a verification script are in `experiments/act/speed/` on branch `ACT-Jackson-m1360`.

*Table 6. Differences between the uncompressed models and m1360.*

| Item | avg003 / edges | m1360 |
|---|---|---|
| Action target k (k = 0…99) for an observation at frame t | expert action at t + k | expert action at t + ⌊1.36·k + 0.5⌋ (span 135 frames) |
| Training | from scratch, 200k steps (edges: resumed to 220k on 229 eps) | resumed from the same v6 200k state, +8k steps on the 229 eps |
| Export | weighted average (avg003: 180k/190k/200k; edges: 30% avg003 + 70% 220k) | equal average of 206k, 207k, 208k |
| Inference | temporal ensembling, k = 0.003, one action per step | unchanged |

**How the targets are compressed.** `train_speed.py` replaces LeRobot's dataset index query for the action key only. For the k-th predicted position it returns the expert action at t + ⌊1.36·k + 0.5⌋, so positions 0, 25, 50 and 99 correspond to demonstration offsets 0, 34, 68 and 135. Indices beyond the end of an episode are clamped to the last frame and marked as padding. Before training, the script verifies inside the DataLoader workers that the observation indices are unchanged and that the action indices follow the formula. After training, it verifies that the normalization statistics equal those of the 200k checkpoint.

**Results.** All local tests use paired scenes: for each seed, every model faces the same block positions, lighting and instructions. Counts are reproduced from `episodes.csv` with `verify.py`; times are median simulated completion times of successful episodes, (steps + 1) / 60.

1. **Compression rate: 1.36 is selected.** Table 7 compares the rates on the blind test (25 new seeds × 4 episodes; ±3 cm, ±5 cm, dim light, ±6.5 cm, and ±5 cm with dim light, 20 scenes each).

*Table 7. Selection of the compression rate (blind test unless noted).*

| Rate | Model | Four conditions within ±5 cm | ±6.5 cm | Median time | Shorter than edges |
|---|---|---:|---:|---:|---:|
| 1.00 | edges | 80/80 | 20/20 | 34.50 s | – |
| 1.20 | mean678 | 80/80 | 19/20 | 29.53 s | 1.17× |
| **1.36** | **m1360** | **80/80** | **19/20** | **26.52 s** | **1.30×** |
| 1.55 | (exploratory) | 8/8 (two ordinary batches) | 3/4 | – | – |

- Rate 1.55 lost success at ±6.5 cm in screening and was not pursued.
- m1360 and mean678 each fail one, different, ±6.5 cm scene (McNemar p = 1), so the higher rate does not reduce success.
- m1360 is faster than mean678 in all 98 scenes where both succeed, by a median of 3.00 s (range 2.48–5.52 s; sign test p = 6 × 10⁻³⁰), and faster than edges in all 99 paired successes, by a median of 8.00 s.
- The episode shortens less than the rate: 1.30× at rate 1.36 and 1.17× at rate 1.20.

2. **Targeted data: m1360 is kept rather than fix19.** The five m1360 failures found during development had the green block far toward −y. fix19 added 36 demonstrations around them (265 in total) and was trained with the same recipe (Table 8).

*Table 8. m1360 vs. fix19.*

| Test | Scenes | m1360 | fix19 |
|---|---:|---:|---:|
| Replay of the batches containing the known failures | 20 | 15/20 | **20/20** |
| Fresh: five blind conditions (30 new seeds) | 100 | 100/100 | 100/100 |
| Fresh: green block at −6.5 to −4.3 cm in y | 20 | **19/20** | 17/20 |
| **Fresh, total** | **120** | **119/120** | 117/120 |
| Median time (fresh) | | 26.53 s | 26.55 s |

fix19 fixed every known failure, but on new scenes it was not better (3 vs. 1 discordant scenes, McNemar p = 0.62), and in the targeted condition it lost two scenes that m1360 solved. The replay scenes were used to choose the extra data, so only the fresh scenes measure generalisation. m1360 was therefore kept.

3. **Public evaluation.** Each model was submitted once to the course's public evaluation (50 episodes). avg003, mean678 and m1360 all succeeded in 50/50, with reported total runtimes of 1 h 39 min, 1 h 36 min and 1 h 14 min; m1360 is 22.9% faster than mean678.
 <!-- The local tests used the simulator code of the pinned `ACT-Eric` revision `94cb8b1`, before course fix #4 (as in Appendix A.5). -->

## 5. Discussion *(Entry Level)*

**Lessons learned.**
1. **Align the recording distribution with the evaluation first; the verifier tells you, the loss does not.** v0 and v1 have the same loss curves but 0% vs. 10% success.
2. **Close the loop often.** Open-loop 100-step chunks cannot correct centimetre errors. Temporal ensembling was decisive at every stage. It also fixed 20 of v2b's 22 far-green failures without retraining (Section 4.2).
3. **The policy copies the demonstration's habits.** Pauses in the demonstrations became stalls, and a too-high gripper-close height became misses. Fixing the demonstration design (v3b → v6) gave more improvement than adding data. Adding 149 episodes of a flawed design (v2) reduced success from 38% to 6%.
4. **Grasp tolerance is directional.** A diagnosis run that deliberately offset the green grasp by ±1.2 cm showed a narrow +x tolerance. Shifting the demonstrated grasp point by 0.6 cm took success from 80% to 100%. Small, measured changes to one factor beat broad changes.
5. **Evaluate with care.** Single episodes are not reproducible, because rendering is nondeterministic: re-running 10 identical scenes gave only 5/10 identical outcomes. Rerunning the same seed mostly repeats the same scenes. We therefore compare settings by success rate with confidence intervals on fresh seeds, and use paired tests when the scenes are identical.

**Challenges.** RTX 50-series (Blackwell, sm_120) GPUs are not supported by the pinned PyPI `torch` 2.7 cu126 wheel ("no kernel image is available"). We installed torch from the CUDA 12.8 index for training. The course fix (#4) arrived late and invalidated all earlier rollout numbers, so we re-ran every final evaluation with paired seeds.

**Limitations and future work.**
- The `main` rollout log records only success or failure, so the per-block failure mode of v2b is inferred from position correlations and from the ensembling test, not observed directly.
- act_v6 and avg003 cannot be separated with 250 episodes, and completion time does not separate them either (median difference −0.07 s, p = 0.16). A harder test, such as out-of-range placements and lighting, is needed.
- Our results hold within the ±5 cm recording range. Generalisation beyond it, for example to a different private leaderboard configuration, was only partially probed (±6.5 cm stress test).

## 6. Work Distribution *(Entry Level)*

**Strategy.** We split the group by policy family. Each line collected its own demonstrations, trained its models, and reported its success rate on the official evaluation. The data-collection pipelines were largely the same: all used the provided state machine with the recording area moved onto the evaluation area, and with similar lighting ranges. The differences in the results therefore come mostly from the model and its inference mode. SmolVLA v7 was even trained on the same v6 demonstrations as act_v6.

*Table 9. Comparison of policy families (official evaluation unless noted).*

| Family | Data | Key settings | Success |
|---|---|---|---|
| **ACT** (act_v6 / avg003) | v6, 198 / 200 state-machine eps | 200k steps, temporal ensembling | **250/250 each** on `60e3e6e` (incl. ±5 cm) |
| ACT (v2b) | 175 state-machine eps | 60k steps, 100-step open loop | 188/250 on `60e3e6e` |
| SmolVLA v7 | v6 (198 eps), name/colour instructions alternated | fine-tuned from `smolvla_base`, 30k steps, batch 32, frozen VLM, overlapping-chunk averaging (stride 10) | 83/100 on `60e3e6e` (name instructions 50/51, colour instructions 33/49) |
| SmolVLA v5 (earlier) | 310 eps (IK + cuRobo state machines) | same recipe | 24/50 (pre-fix simulator) |
| Diffusion Policy | 120 manual episodes (30 Approach per color, 30 shared Place) | Four policies, 5k training steps each, XYZ supervision for Approach, vision-based descent gates, scripted grasp and release | 0/5 per order (two orders, local evaluation) |
| Diffusion Policy (horizon study) | existing dataset, unchanged | 60 Hz control; horizons tuned, best To/T/Ta = 2/48/24 | 6% |
| GR00T N1.5 | v6 (198 eps), odd episodes relabelled with colour instructions | fine-tuned from `nvidia/GR00T-N1.5-3B` on a Colab T4: only the action-head projector trained (518 M of 2.4 B), fp16, 2k steps, batch 8, 16-action chunks | 0/7 (pre-fix simulator `99327bf`) |

ACT was selected: it is the only family that reached 100% on the corrected simulator, and its failures did not depend on instruction wording.

*Table 10. Member roles and contributions (summary; details of individual contributions in Appendix A). Percentages must sum to 100%.*

| Member | Role | Responsibilities | Contribution |
|---|---|---|---|
| 向子聰 (GitHub `remww`, Eric) | – | ACT main line: state-machine diagnosis and fixes, v0–v6 datasets, act_v6 training, inference ablations, coverage verification | **TODO**% |
| 簡惟捷 (GitHub `mumi5487`, Jackson) | Poster | ACT reproduction from scratch, checkpoint averaging (avg003), corner re-recording, stress tests | **TODO**% |
| 李安之 (GitHub `ajcc3623`) | Presentation speaker | ACT v1–v3 and v2b datasets and training, checkpoint selection; first-frame stale-observation diagnosis; green-bridge grasp/COM diagnosis; published v2b dataset and checkpoint | **TODO**% |
| 陳柏夆 (GitHub `daniel1688tw`) | – | SmolVLA pipeline (cuRobo data, v5, v7 on v6 data) | **TODO**% |
| 陳昱綾 (GitHub `yulinglingling`) | – | Diffusion Policy: recorded 120 manual demonstrations, trained three color-specific Approach policies and a shared Place policy, and evaluated the integrated rollout | **TODO**% |
| 黃銘宇 (GitHub `freddy645645`) | – | GR00T: T4 port of LeRobot's GR00T N1.5, Colab pipeline, fine-tuning on v6 data, closed-loop evaluation with rollout diagnostics, policy probe | **TODO**% |
| 葛岱岩 (GitHub `DerekKO226`) | Report | Diffusion Policy: dataset-vs-rollout distribution check, horizon study (To/T/Ta) for 60 Hz control; paired re-evaluation of all ACT checkpoints on `60e3e6e` | **TODO**% |

## 7. Resources *(Entry Level)*

**Best checkpoints (tied):** act_v6 and avg003. Revisions are the ones evaluated in Section 4.2.

| ACT experiment | Dataset | Checkpoint | Code and full log |
|---|---|---|---|
| **act_v6** (Eric; main pipeline of this report) | https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6 (rev `288aa9f`) | https://huggingface.co/Eric-Hong/act-toyblocks-entry (rev `16a9bad`) | https://github.com/DerekKO226/physical-ai26-course-project/tree/ACT-Eric |
| **avg003** (Jackson) | not published | https://huggingface.co/Mumi5487/toy-blocks-act-avg003 (rev `6461bed`) | https://github.com/DerekKO226/physical-ai26-course-project/tree/ACT-Jackson |
| v2b (李安之) | https://huggingface.co/datasets/ashleeeeeyyyyy/toy-blocks-v2 | https://huggingface.co/ashleeeeeyyyyy/toy-act-v2b (rev `a111eef`) | https://github.com/DerekKO226/physical-ai26-course-project/tree/toy-blocks-v2 |

- **Paired evaluation:** logs, evaluation files and analysis scripts are on branch `eval/act-toy-blocks-comparison`, under `evaluations/act_toy_blocks/`.
- **ACT m1360 (speed-up, Section 4.3):** training, averaging and evaluation scripts, per-episode results (`episodes.csv`) and `verify.py` are on branch `ACT-Jackson-m1360`, under `experiments/act/speed/`;
- **Other policy families:**
  - SmolVLA v7: https://huggingface.co/daniel1688/smolvla-toyblocks-v7 (branch `smolVLA`).
  - GR00T N1.5: https://huggingface.co/freddyhh/groot-n1.5-toyblocks (rev `a91e81b`), branch `groot-toy-blocks`, full report `experiments/groot_toy_blocks/RESULTS.md`.
  - Diffusion Policy: [Toy Blocks checkpoints](https://huggingface.co/yulinglingling/diffusion-toyblocks-entry) (rev `a06f932`, three color-specific Approach policies, a shared Place policy, and a blue-block descent classifier).
- **Repository:** https://github.com/DerekKO226/physical-ai26-course-project

## References

1. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS 2023.
2. J. Gao et al. *A Taxonomy for Evaluating Generalist Robot Manipulation Policies (STAR-Gen).* IEEE RA-L 2026.
3. M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg. *DART: Noise Injection for Robust Imitation Learning.* CoRL 2017.
4. R. Cadene et al. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch.* 2024.
5. NVIDIA. *Isaac Sim* and *Isaac Lab* documentation, 2026.
6. C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023.

## Appendix A. Individual Contributions

This appendix expands the summary in Table 10 (Section 6) for members whose lines are not covered in the main text.

### A.1 李安之 (ajcc3623): ACT v1–v3 and v2b

Hardware: RTX 3060 12 GB. All numbers below were measured before course fix #4.
- **Data.** v1 used the course defaults (52 eps): 0/30. v2 moved the centres onto the evaluation centres, used a ±5 cm range and the evaluation lighting (106 eps); 60k steps reached 84/90 on seeds 42/7/123. v2b added 69 episodes with the same recipe (175 eps) and reached 90/90. On the corrected simulator, the same v2b weights score 188/250 (Section 4.2).
- **First-frame bug.** After a reset, the first camera frame still showed the previous scene. With 100-step open-loop chunks, the first 1.67 s of actions were planned from the wrong image. We added a `--rerender_on_reset` option that re-renders after the reset; course fix #4 later did the same.
- **Green-bridge slips.** The mesh's centre of mass is offset about (−0.6, +1.55) cm from the body origin, so the default grasp held the block about 2.4 cm off its centre of mass, at its edge. Moving the grasp onto the centre of mass made the expert succeed 20/20 instead of 15/20. However, a policy trained from scratch on the new grasp (v3, 122 eps) dropped to 53/90, and fine-tuning v2 on it gave 0/16. Mixing two grasp points that are 2.5 cm apart confused the policy.
- **Checkpoint variance.** Later checkpoints were often worse (v2b 60k/70k/80k: 30, 24, 18 of 30; v2 100k: 20/30), so every checkpoint has to be evaluated.
- **Difficulties.** With a 12 GB GPU, 60k steps took about 4.8 h and 30 evaluation episodes took 1–1.5 h, which limited the number of ablations. Temporal ensembling measured 42/90 on the pre-fix simulator, the opposite of the post-fix result, which shows that the pre-fix numbers cannot be compared with the final ones.

### A.2 黃銘宇 (freddy645645): GR00T N1.5

Hardware: Google Colab Tesla T4 (15 GB VRAM, 12 GB host RAM). All numbers below were measured before course fix #4 (simulator `99327bf`). Full report: `experiments/groot_toy_blocks/RESULTS.md` on branch `groot-toy-blocks`.
- **T4 port.** LeRobot's GR00T N1.5 (3 B) assumes bf16 and FlashAttention 2, which the T4 (sm_75) lacks. Patches in `scripts/colab/groot_t4/` switch attention to SDPA and run in fp16. Checkpoints store only the trainable parameters, because saving the full model with optimiser state ran out of host RAM. Even so, only the action-head projector (518 M of 2.4 B parameters) fits in training; training the diffusion transformer or the vision tower as well needs about 46 GB.
- **Data and training.** A first run on 14 of our own coverage-checked demonstrations (step 500) scored 0/3. The final run used the v6 dataset (198 eps), with every odd episode relabelled with the colour form of the instruction, because GR00T is language-conditioned and the evaluation words the task both ways. Training: 2k steps × batch 8 (0.035 epoch), 84 min, loss 0.519 → 0.015.
- **Result.** 0/7 in closed loop (seed 42: 0/5, seed 0: 0/2, then the Colab VM was reclaimed). Rollout diagnostics (per-block lift, in-box time, gripper changes, video per episode) show the same failure every time: within 4–15 s the arm moves to the box and stays there, whether or not a block is held. Slipped grasps are not recovered, and only the green bridge was ever placed (once).
- **Probe.** The rollout input path is identical to the dataset path (0.000 rad), so the failure is not a preprocessing bug. Swapping the joint state moves the predicted chunk by 0.33 rad, swapping the images by 0.11–0.20 rad, and swapping the instruction by 0.002 rad: the policy is dominated by joint state and ignores the language. The offline first-action error (0.016 rad) does not beat a policy that holds the current joints (0.017 rad), so it is not a useful offline metric for absolute joint targets.
- **Difficulties.** One 60 s episode took about 10.5 min on the T4, and Isaac Sim plus GR00T used 11.4 of 12 GB host RAM. Seeing as many samples as act_v6 would take about 100 T4-hours. We therefore stopped the GR00T line and recommend ACT.

### A.3 葛岱岩 (DerekKO226): Diffusion Policy horizon study

- **Data.** The dataset was left unchanged. We compared its distribution with the rollout scenes and found only small differences, so data was not the bottleneck. The study instead asked whether Diffusion Policy can solve this kind of task at all.
- **Horizons.** The Diffusion Policy paper [Chi et al., 2023] trains and evaluates on 10 Hz data, whereas this project records and runs at 60 Hz. After tuning the horizons, an observation horizon of To = 2 frames worked best, which agrees with the paper. The prediction horizon T and the action-execution horizon Ta, however, could not be carried over from the paper's design, and none of the settings we tested worked well.
- **Result.** The best setting, To/T/Ta = 2/48/24, reached only 6% success. We therefore did not use Diffusion Policy for this task.

### A.4 陳柏夆 (daniel1688tw): SmolVLA

Hardware: one 24 GB GPU. v3–v5 were measured before course fix #4; v7 was measured on `main` `60e3e6e`. Full write-up: `README.md`, `docs/smolvla_act6.md` and `docs/smolvla_toyblocks.md` on branch `smolVLA`.
- **cuRobo state machine (v5 data).** A new state machine (`toy_blocks_collection_curobo.py`) plans the long transit moves with cuRobo `MotionGen` around the table and box walls, and keeps the IK controller for the short vertical moves; `generate.py --planner ik|curobo` selects it. Recording used the evaluation centres with ±6 cm, light intensity 2000–8500, colour temperature 2800–6800 K, and name and colour instructions sampled 50/50. The data comprised 116 IK episodes, 194 cuRobo episodes and 310 in all (609,416 frames).
- **Training.** Fine-tuned from `lerobot/smolvla_base` (rev `d9f33c94`) with the VLM frozen and the action expert trained: 30k steps, batch 32, lr 1e-4 with 1k warm-up steps and cosine decay, about 3 h per run.
- **v5 results.** Same recipe, different data: cuRobo only (v3) 1/18 and IK only (v3ik) 2/24, both with three envs and stopped early; both data sources (v5) 24/50 with one env (48%, 95% CI 34–62%; 2.02 blocks in the box on average). With failure diagnostics added to `rollout.py` (`ROLLOUT_DIAG=1`) and `analyze_eval.py`, the main failures were a red block that was never picked up (19 episodes) and a blue block dropped in transit (16 times); name and colour instructions did about equally well (13/28 vs. 11/22).
- **1 env vs. 3 envs.** The same v5 checkpoint scored 33% with three envs: env 0 matched the single-env rate, while envs 1 and 2 were much worse. One candidate cause is that every env spawns its own `DomeLight`, so the scene is brighter than in the single-env training data; this is not confirmed. Only single-env results are reported.
- **v7 (final).** Trained on the v6 demonstrations (198 eps), with name and colour instructions alternated by episode index (99 each) by `act6_language.py`; images, states and actions are unchanged. Backbone: SmolVLM2-500M-Video-Instruct (16 layers, frozen; images padded to 512 × 512). Only the action expert and the state projection are trained: 30k steps, batch 32 (≈ 2.13 epochs). At inference, the new `--smolvla_ensemble_stride=10` option predicts 50 actions every 10 steps and averages the overlapping predictions (up to 5 per step).
- **v7 results.** 43/50 on seed 42 and 40/50 on seed 20261214 (83/100). Name instructions succeed 50/51 and colour instructions 33/49; 16 of the 17 failures used colour instructions, but the two instruction groups faced different layouts, so the cause is not isolated. The second seed was chosen after the model and inference settings were frozen. An audit script (`audit_act6.py`) checks the evaluation file hash and episode completeness and compares each evaluation layout with the training layouts: the closest one differs by at least 10.40 mm (seed 42) and 11.73 mm (seed 20261214). An earlier 50/50 on the pre-fix simulator is superseded.

### A.5 簡惟捷 (mumi5487, Jackson): ACT reproduction, checkpoint averaging and corner re-recording

Hardware: RTX 4080 16 GB; Isaac Sim 5.1 on Windows for recording and rollout, LeRobot 0.4.4 under WSL (Ubuntu 22.04) for training. All numbers below were measured before course fix #4, with the simulator code of the pinned `ACT-Eric` revision `94cb8b1` and the public evaluation file of `main` `c167fd0`; the paired re-evaluation of avg003 on `60e3e6e` is in Section 4.2. Full write-up: `experiments/act/README.md` on branch `ACT-Jackson`; `experiments/act/verify.py` recomputes every success count, time and paired statistic from the archived per-episode logs, without a GPU or simulator.
- **Small-data diagnosis.** Early datasets grew from 31 to 51 state-machine episodes. Repeated checks on the same scenes showed that the green block was missed, or held while the arm stalled, near particular edges of its range. Targeted re-recordings restricted only the initial positions, and the expert still completed all three blocks. On a fixed 10-episode regression set and an extra 50-episode set: 51 eps 8/10; 59 eps (+8 with the green block at high x) 10/10 and 43/50; 68 eps (+9 more) 8/10 and 49/50; a 75/25 weight mix of the 59- and 68-episode models 10/10 and 46/50. These seeds were used to choose where to re-record, so they are not an independent estimate.
- **Retraining v6 from scratch.** Using the `ACT-Eric` state machine and rollout code but none of the group's data or weights, 11 recording batches gave 201 attempts and 200 distinct episodes (455,000 frames at 60 Hz). The 200 episodes, and the later 229, passed the object-pose, object-property and image-augmentation coverage checks. ACT was trained from scratch for 200k steps (seed 42, batch 8, lr 1e-5, KL weight 10), saving every 10k steps.
- **Checkpoint averaging and temporal ensembling.** On a 20-episode development set (seed 73517), all three candidates succeeded 20/20, so they were ranked by median completion time: te01 (200k, k = 0.01) 34.68 s, avg01 (180k/190k/200k weighted 0.2/0.3/0.5, k = 0.01) 34.80 s, avg003 (same weights, k = 0.003) 34.50 s. The 200k checkpoint alone with k = 0.003 was not tested, so the speed-up cannot be attributed to one change.
- **Public evaluation (200 episodes).** Seeds 42, 0, 123 and 2026 × 50 with 4 parallel envs: te01 200/200 (median 34.82 s), **avg003 200/200 (34.49 s)**, edges 199/200, late 197/200. In the 100 episodes whose initial objects, lighting and instruction match exactly, avg003 is faster than te01 in 88, by a median of 0.28 s.
- **Corner re-recording.** At ±6.5 cm, te01 and avg003 both scored 29/32 on a development set; in the three failures, the green block sat 6.0–6.4 cm from its centre in x and 4.3–6.4 cm in y. Keeping the 200 episodes, 32 extra attempts at the two upper corners and over the full ±6.5 cm range kept 29 episodes (229 in total, 520,975 frames). Training continued from 200k to 220k with the original normalisation statistics, and two averages were exported with k = 0.003: **edges** (30% avg003 + 70% 220k) and **late** (35% 210k + 65% 220k).
- **Stress tests.** Only the placement range or lighting of a standalone evaluation file was changed, with the same success criterion and 60 s limit. avg003 and edges both scored 40/40 at ±3 cm, at ±5 cm and in dim light (intensity 1200–2400). At ±6.5 cm, avg003 scored 35/40, edges 39/40 (5 episodes fixed, 1 broken; all 40 paired) and late 38/40; the P95 completion time of successful episodes rose from 35.48 s (avg003) to 38.55 s (edges). In the corner tests, edges scored 16/16 against avg003's 11/16 (upper right) and 15/16 (upper left); the upper-left set shares its seed with the re-recording and counts only as a regression check.
- **Selection and remaining failures.** avg003 was submitted as the main model, because it was perfect on the public set and faster than te01; edges was kept for the wider-range study. The remaining failures of edges (one on the public set and one at ±6.5 cm) both left the red block outside the box, with the green and blue blocks already inside.
