# Group 4 · Toy Blocks Collection · ACT m1360

**[下載 m1360 模型權重與前後處理器（Hugging Face）](https://huggingface.co/Mumi5487/toy-blocks-act-m1360)** · [#43 版本檔案](https://huggingface.co/Mumi5487/toy-blocks-act-m1360/tree/0bba18aff952e3b4afdcf676dc7e5c36ec70a15e) · [下載指令](experiments/act/speed/RUN.md)

**Public #43 · 50/50 · 1 h 14 min**（2026/12/19）。和同樣滿分的 #40 相比，官方顯示總耗時從 96 分鐘降至 74 分鐘，減少約 22.9%。這是兩次 Public 的觀測差距，Private 尚未驗證。

**[英文報告摘要與完整方法](experiments/act/speed/README.md#report-summary)** · [泛化比較](experiments/act/speed/README.md#generalization) · [重現指令](experiments/act/speed/RUN.md) · [逐場數據](experiments/act/speed/episodes.csv) · [早期 ACT 紀錄](experiments/act/README.md)

### 如何加速

從自行訓練的 v6 200k 存檔出發，用 200 筆原始示範與 29 筆邊界示範續訓 8,000 步。保持觀測時間不變，將第 k 個動作目標取自專家第 `t + floor(1.36 × k + 0.5)` 幀。平均 206k、207k、208k 三份權重，推論時每步觀測、預測 100 步，用 Temporal Ensembling（0.003）融合重疊預測，只執行當前一步。

|實驗|對照|m1360|解讀|
|---|---:|---:|---|
|官方 Public 50 場|mean678 50/50|50/50|計整次實際耗時|
|本機 100 場配對盲測|mean678 99/100|99/100|成功回合模擬時間中位數從 29.53 秒降至 26.52 秒|
|本機 120 場新種子對照|fix19 117/120|119/120|兩版在前五組均為 100/100，差異集中在綠色積木偏移|

後續補錄 36 筆的 fix19 在已知難例由 15/20 改善到 20/20，但新場景未勝過 m1360。**另測 200/200 屬於 fix19 的一般場景測試**。本分支提供程式與評測資料，權重、影片與原始示範未納入 Git。舊分支的 Hugging Face 連結提供 avg003。

---

# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## License

MIT — see [LICENSE](LICENSE).
