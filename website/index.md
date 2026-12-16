---
hide:
  - navigation
---

# Toy Blocks Collection with ACT

**TAICA 2026 Physical AI course project · Group 4**

A simulated Franka Panda arm must pick up three blocks (a green bridge, a blue
cylinder and a red triangle) and put them into a storage box within 60 s. We
trained an Action Chunking Transformer (ACT) on 198 scripted demonstrations
recorded in Isaac Lab. Over six rounds of evaluation feedback, the success rate
rose from **0/50 to 50/50**. On the corrected course simulator, our two best
checkpoints each succeed in **250/250** paired episodes.

[Read the report](report/entry_level_report.md){ .md-button .md-button--primary }
[Evaluation results](report/data/eval/report.md){ .md-button }
[Source code](https://github.com/DerekKO226/physical-ai26-course-project-group4){ .md-button }

## Rollouts

Three consecutive episodes of the final act_v6 policy (temporal ensembling) on
the official evaluation file, seed 42. All three succeed. Each video shows the
wrist camera on the left and the front camera on the right.

<figure class="video-main" markdown>
<video controls muted loop playsinline preload="metadata" poster="assets/videos/act_v6_seed42_ep001_poster.jpg" src="assets/videos/act_v6_seed42_ep001.mp4"></video>
<figcaption>Episode 1: the bridge, cylinder and triangle enter the box at 11.9 s, 24.5 s and 37.1 s</figcaption>
</figure>

<div class="video-grid" markdown>

<figure markdown>
<video controls muted loop playsinline preload="metadata" src="assets/videos/act_v6_seed42_ep000.mp4"></video>
<figcaption>Episode 0, done at 36.8 s</figcaption>
</figure>

<figure markdown>
<video controls muted loop playsinline preload="metadata" src="assets/videos/act_v6_seed42_ep002.mp4"></video>
<figcaption>Episode 2, done at 37.0 s</figcaption>
</figure>

</div>

## Final results

Evaluated on the corrected course simulator (`main` `60e3e6e`). All three
checkpoints faced identical block positions, lighting and instructions for each
seed, so the comparison is paired.

| Checkpoint | Official eval (±3 cm) | Harder eval (±5 cm) | Total | Wilson 95% CI |
|---|---:|---:|---:|---:|
| **act_v6** | **150/150** | **100/100** | **250/250** | 98.5–100% |
| **avg003** | **150/150** | **100/100** | **250/250** | 98.5–100% |
| v2b (100-step open loop) | 119/150 | 69/100 | 188/250 (75.2%) | 69.5–80.1% |

![Successes per seed for the three ACT checkpoints](report/figures/fig_final_seeds.png)

## How we got there

Each data version changed one factor, chosen from the failures of the previous
round. The verifier checked dataset coverage against the evaluation area before
each training run.

| Version | Change | Success (seed 42, 50 eps) |
|---|---|---:|
| v0 | course default recording area | 0/50 |
| v1 | recording centred on the evaluation area; temporal ensembling | 17/50 |
| v3b | align-and-descend with up to 3 cm perturbation | 30/50 |
| v4 | descend fully before closing; no idle segments | 40/50 |
| **v6** | green grasp target shifted −0.6 cm in x | **50/50** |

![Success per dataset version and inference mode](report/figures/fig_iteration.png)

These iteration runs used the simulator before course fix #4. The final
results above were re-run after that fix.

## What is on this site

<div class="grid cards" markdown>

-   **[Entry Level Report](report/entry_level_report.md)**

    Task, data collection, model and training, data-quality analysis with the
    ontology verifier, evaluation-feedback iterations, and the final paired
    evaluation.

-   **[Paired Evaluation Results](report/data/eval/report.md)**

    Per-seed success, McNemar tests and every failure scene of the three ACT
    checkpoints on `main`.

-   **[Course Docs](guide/getting_started.md)**

    How to use the framework: recording demonstrations in Isaac Lab, verifying
    datasets, training LeRobot policies and running rollouts.

-   **[Models and Datasets](report/entry_level_report.md#7-resources-entry-level)**

    Hugging Face links to the datasets and checkpoints, and the branches with
    code and full logs.

</div>
