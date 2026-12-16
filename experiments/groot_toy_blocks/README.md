# GR00T N1.5 on Toy Blocks Collection

GR00T N1.5 (3B, through LeRobot 0.4.4) fine-tuned on the teammates' 198-demo dataset and evaluated in closed loop
with the course evaluator, on a single Tesla T4.

**Result: 0 / 7 closed-loop successes; the report recommends the team's ACT policy instead.**

- Final report: [RESULTS.md](RESULTS.md)
- Weights: [`freddyhh/groot-n1.5-toyblocks`](https://huggingface.co/freddyhh/groot-n1.5-toyblocks) on Hugging Face, model card [hf_model_card_v6.md](hf_model_card_v6.md)

## Layout

| Path | Content |
|---|---|
| `build_notebooks.py` | Source of the stage notebooks (edit here, then regenerate) |
| `notebooks/0N_*.ipynb` | Stage notebooks: 01 setup, 03 fetch, 04 train, 05 rollout, 06 benchmark, 07 probe |
| `specs/` | Verification specs filled with the **evaluation** distribution (block start areas, light, name/color references) |
| `bench_offline.py` | Inference latency / VRAM / open-loop error of a checkpoint on held-out episodes |
| `probe_policy.py` | What the checkpoint conditions on: horizon error vs. "hold still", image/text/state sensitivity |
| `test_rollout_diag.py` | Mock-scene test of the rollout diagnostics (`packages/simulator/.../rollout_diag.py`) |
| `artifacts/` | Metrics JSON per stage, loss curve, rollout logs with diagnostics, coverage figures (episode videos `*_videos/*.mp4` are git-ignored) |
| `../../scripts/colab/` | VM bootstrap, repo shipping, stage runner, state sync, pipeline, GR00T T4 patches |

## Environment

| Component | Version / value |
|---|---|
| Machine | Google Colab GPU runtime: NVIDIA Tesla T4 (15 GB VRAM, compute capability 7.5), 12 GB host RAM, 2 vCPU |
| Driver | NVIDIA 580.82.07 (CUDA 13.0 driver API) |
| Python | 3.11 (`.venv-sim`, built by `scripts/colab/setup_colab_vm.sh` with `scripts/install_sim_host.sh`) |
| Simulation | Isaac Sim 5.1.0, Isaac Lab 0.54.3, LeIsaac 0.4.0 |
| Learning | LeRobot 0.4.4, PyTorch 2.7.0 (CUDA 12.8), transformers 4.57.6, peft 0.22.0 |
| Base model | `nvidia/GR00T-N1.5-3B` |
| Patches | `scripts/colab/groot_t4/` on `PYTHONPATH` with `GROOT_T4_PATCH=1` (see below) |
| Client | Colab CLI (`colab`), authenticated; the stages run on the runtime over SSH |

## Reproduce

```bash
bash scripts/colab/pipeline.sh   # defaults = the run in RESULTS.md: dataset Eric-Hong/toyblocks-collection-act-v6@288aa9f,
                                 # STEPS=2000 BATCH=8 HOLDOUT=2 TAG=v6 EVAL_ROUNDS=5 ROLLOUT_SEEDS="42 0"
```

The pipeline allocates a T4 runtime, sets it up (`push_repo.sh`, `01_setup`), and runs the stages in order, each
through `run_stage.sh`; it skips stages whose results are already present locally:

| Stage | Parameters | Output |
|---|---|---|
| `03_fetch` | `HF_DATASET HF_REVISION DATASET`: download, color relabel of odd episodes, coverage check against `specs/` | `artifacts/dataset_<DATASET>.json` |
| `04_train` | `STEPS SAVE_FREQ BATCH HOLDOUT TAG` | checkpoint, pulled to `checkpoints/groot_toyblocks_t4_<TAG>/` |
| `06_benchmark` | `TAG HOLDOUT` | `artifacts/offline_<TAG>.json` |
| `05_rollout` × seed | `TAG SEED EVAL_ROUNDS HORIZON ROLLOUT_DIAG` | `artifacts/rollout_<TAG>_s<SEED>.json` |
| `07_probe` | `TAG DATASET` | `artifacts/probe_<TAG>.json` |

A single stage can also be run by hand: `bash scripts/colab/run_stage.sh t4 04_train STEPS=2000 TAG=v6`.
Each stage starts a fresh kernel and reads its `KEY=VALUE` parameters from the environment; the executed
notebooks are written to `runs/` (git-ignored).

## What had to change for a T4 (and why)

| Problem on the T4 VM | Fix | Where |
|---|---|---|
| Isaac Sim finds no Vulkan GPU: Colab ships the driver's RTX libraries but no ICD manifest | Register `nvidia_icd.json` and the EGL vendor file, link `libcuda.so` | `scripts/colab/setup_colab_vm.sh` |
| No FlashAttention 2 on sm_75 (Eagle forces it on SigLIP) | Redirect `flash_attention_2` → SDPA in `PreTrainedModel.__init__` | `scripts/colab/groot_t4/` |
| No bf16 tensor cores; GrootPolicy's `autocast(bf16, enabled=False)` also *disables* Accelerate's fp16 autocast | `--policy.use_bf16=false` + fp16 autocast around `GR00TN15.forward/get_action` + Accelerate fp16 GradScaler | same |
| 15 GB VRAM / 12 GB RAM for a 3B model | Frozen 1.9B params in fp16 (the bf16 Eagle backbone is cast explicitly), 518M trainable in fp32; fp32 Beta sampler | same |
| Checkpoint save OOM-killed (safetensors serializes 6 GB model + 4 GB AdamW in RAM) | Store trainable parameters only (2.6 GB), rebuild frozen ones from `nvidia/GR00T-N1.5-3B` at load; skip optimizer state | same |
| GR00T built in host RAM next to Isaac Sim is OOM-killed during rollouts | `GROOT_T4_LOAD_DEVICE=cuda` builds it on the GPU | same |
| torchcodec 0.10 (cu128) in `.venv-sim` lacks CUDA NPP libraries | `--dataset.video_backend=pyav` | `04_train`, `bench_offline.py` |
| `colab exec` drops its connection mid-stage; VM inbound link ~70 KB/s | Stages run detached on the VM and are polled over SSH; only missing commits are sent over SSH | `run_stage.sh`, `push_repo.sh` |
