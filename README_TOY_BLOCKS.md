# Toy Blocks Collection：ACT 實驗紀錄

本 branch（`toy-blocks-v2`）是我們在 **Toy Blocks Collection** 任務（`HCIS-ToyBlocksCollection-SingleArm-v0`）上的進度：
用助教提供的 state machine 收示範資料，訓練 LeRobot ACT，再用 `eval/toy_blocks_collection_eval.py` 評估。
原專案說明見 [README.md](README.md)。

## 目前最佳結果

> **重要：** 本頁的數字都是在課程 **fix #4 之前**的模擬器上測的。fix #4 對齊了收資料和評估時的關節阻尼，也加入 reset 後重新渲染（等同我們的第一幀修正），之前的評估結果因此不能直接跟修正後比較。
> 在修正後的模擬器（`main` `60e3e6e`）上，組員用相同的成對評估重新測了同一組 v2b 權重：
>
> | v2b 60k（100 步 open loop） | 官方評估（±3 cm） | 較難的評估（±5 cm） | 合計 |
> |---|---|---|---|
> | 修正後的模擬器 | 119/150 | 69/100 | **188/250（75.2%）** |
> | 同一組權重，改開 temporal ensembling | 未測 | 88/100 | |
>
> 失敗主要集中在綠色積木離機器人較遠（+3 cm 以上）的場景；改開 ensembling 後，這類失敗從 22/29 降到 3/29。
> 小組最終採用的模型是 act_v6 / avg003（修正後 250/250）。詳見[小組報告](https://github.com/DerekKO226/physical-ai26-course-project-group4/blob/report/entry-level/report/entry_level_report.md)第 4.2 節。

以下是 fix #4 之前的結果，保留作為紀錄。

**ACT，`toy-blocks-v2`（175 集），訓練 60k 步（`toy_act_v2b` 060000）。**
公開評估場景，每個 seed 跑 30 集，全部開啟第一幀修正（`--rerender_on_reset 2`），不開 temporal ensembling：

| 評估 seed | 成功 | 成功率 |
|---|---|---|
| 42 | 30/30 | 100% |
| 7 | 30/30 | 100% |
| 123 | 30/30 | 100% |
| **合計** | **90/90** | **100%**（Wilson 95% CI 約 96–100%） |

- 資料集（Hugging Face，公開）：[ashleeeeeyyyyy/toy-blocks-v2](https://huggingface.co/datasets/ashleeeeeyyyyy/toy-blocks-v2)，175 集，424,375 幀，60 fps。
- 模型權重（Hugging Face，公開）：[ashleeeeeyyyyy/toy-act-v2b](https://huggingface.co/ashleeeeeyyyyy/toy-act-v2b)。
- 成功的定義是三個積木都在箱子內。
- 60k 這個 checkpoint 是根據 seed 42 的結果挑的（60k、70k、80k 分別是 30、24、18/30）。seed 7 和 123 沒有參與挑選，合計 60/60。
- 和上一版（106 集，84/90）相比，收法完全相同，只多收了 69 集（新的收集 seed 905），再從頭訓練。上一版的 6 次失敗都是綠色積木（Bridge）在夾爪裡轉動或滑掉。
- 評估 seed 和收集資料的 seed 不重疊。
- **尚未測試：** 不開 ensembling、只關掉第一幀修正（`--rerender_on_reset 0`，也就是預設值）時的成功率。

### 所有評估過的模型

| 模型 | 資料 | seed 42 | seed 7 | seed 123 | 備註 |
|---|---|---|---|---|---|
| v1 | toy-blocks-v1（52 集） | 0/30 | | | 初始位置、燈光和評估場景不一致 |
| v2 30k | toy-blocks-v2（106 集） | 0/30 | | | 訓練不足 |
| v2 60k | toy-blocks-v2（106 集） | 27/30 | 30/30 | 27/30 | 84/90 |
| v2 60k + temporal ensembling | 同上 | 15/30 | 13/30 | 14/30 | 42/90，ensembling 讓成功率掉了一半 |
| v2 60k + ensembling + 關掉第一幀修正 | 同上 | 12/30 | | | |
| v2 100k | toy-blocks-v2（106 集） | 20/30 | | | 失敗都在紅色積木沒抓到 |
| **v2b 60k** | **toy-blocks-v2（175 集）** | **30/30** | **30/30** | **30/30** | **90/90，最佳** |
| v2b 70k | toy-blocks-v2（175 集） | 24/30 | | | |
| v2b 80k | toy-blocks-v2（175 集） | 18/30 | | | |
| v3ft 30k | 從 v2 60k 開始，用 v3 fine-tune | 0/16 | | | 夾爪落在新舊兩個抓取點中間 |
| v3 70k | toy-blocks-v3（122 集），從頭訓練 | 20/30 | 16/30 | 17/30 | 53/90，比 v2 差 |
| v3 80k | toy-blocks-v3 | 2/30 | | | |

## 從頭重現（五個步驟）

以下指令都在 repo 根目錄執行。我們使用的機器是 Ubuntu、RTX 3060 12 GB、driver 570 以上，比課程建議的 16 GB 小，但收集、訓練、評估都能跑。

### 1. 建構環境

```bash
git clone -b toy-blocks-v2 git@github.com:DerekKO226/physical-ai26-course-project.git
cd physical-ai26-course-project
make install-gen   # 一般環境 .venv：訓練、資料檢查、hf 指令（需要先裝 uv 和 ffmpeg，缺少時會提示安裝指令）
make install-sim   # 模擬器環境 .venv-sim：Isaac Sim 5.1，下載約 20 GB
```

- 收集資料和評估要用模擬器環境：每開一個新的終端機，先執行 `source scripts/sim_env.sh`。
- 訓練和 `hf` 指令用一般環境：`.venv/bin/...`，或 `source .venv/bin/activate`。
- 細節和常見問題見原專案的 [docs/getting_started.md](docs/getting_started.md)。

### 2. 收集資料（可跳過，直接用第 3 步下載）

在模擬器環境中執行，175 集是分兩次收的：

```bash
source scripts/sim_env.sh
# 第一次：150 次嘗試，只存成功的，得到 106 集
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_demos 150 --device cuda --enable_cameras --headless --record \
  --use_lerobot_recorder --lerobot_dataset_repo_id local/toy-blocks-v2
# 第二次：接著收，--num_demos 是「現有集數 + 這次的嘗試次數」，94 次嘗試成功 69 次，得到 175 集
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_demos 200 --resume --seed 905 --device cuda --enable_cameras --headless --record \
  --use_lerobot_recorder --lerobot_dataset_repo_id local/toy-blocks-v2
```

- 資料會存到 `datasets/local/toy-blocks-v2`。
- 收完可以檢查涵蓋範圍：
  `uv run python scripts/store.py ingest --dataset datasets/local/toy-blocks-v2`，
  再執行 `uv run python scripts/store.py verify --store stores/toy-blocks-v2 --spec my_specs/toy_object_pose.ttl`。
- 收集時用到的場景設定見下方「資料怎麼收」。

### 3. 資料集位置

- Hugging Face：[ashleeeeeyyyyy/toy-blocks-v2](https://huggingface.co/datasets/ashleeeeeyyyyy/toy-blocks-v2)
  - LeRobot v3.0 格式，175 集，424,375 幀，60 fps，2.66 GB。
  - 輸入是手臂關節狀態，加上 `wrist`、`front` 兩個相機（480×640）。
- 下載到我們腳本預設的位置：

```bash
.venv/bin/hf download ashleeeeeyyyyy/toy-blocks-v2 --repo-type dataset --local-dir datasets/local/toy-blocks-v2
```

資料集和模型都是公開的，不用登入就能下載。

### 4. 訓練模型

```bash
run/train_act.sh local/toy-blocks-v2 toy_act_v2b 80000 --save_freq=10000
```

- 每 10k 步存一次，輸出在 `outputs/train/toy_act_v2b/checkpoints/<步數>/pretrained_model`。
- 最佳的是 060000。70k、80k 反而變差，所以要逐一評估 checkpoint。
- RTX 3060 上約 3.5 步/秒，80k 步約 6.5 小時。
- 超參數見下方「訓練」。

如果不想自己訓練，可以直接下載我們的權重 [ashleeeeeyyyyy/toy-act-v2b](https://huggingface.co/ashleeeeeyyyyy/toy-act-v2b)：

```bash
.venv/bin/hf download ashleeeeeyyyyy/toy-act-v2b --local-dir outputs/train/toy_act_v2b/checkpoints/060000/pretrained_model
```

### 5. 模型評估

```bash
run/rollout_act.sh toy_act_v2b 30 060000 --rerender_on_reset 2 --seed 42 --video_dir outputs/videos/v2b_60k_s42
```

- 參數依序是：訓練名稱、集數、checkpoint，後面接 `scripts/rollout.py` 的參數。
- 任務預設是 `eval/toy_blocks_collection_eval.py`。
- 最後一行會印出 `Final success rate`。
- 我們的 90/90 是 `--seed` 分別為 42、7、123 各跑 30 集。每 30 集約 1–1.5 小時。
- `--rerender_on_reset 2` 是第一幀修正，原因見下方「第一幀 bug」。
- `--video_dir` 會為每一集存 front 和 wrist 影片，並寫出每個積木的結果 `blocks.jsonl`。

## 資料怎麼收

示範動作由助教的 `ToyBlocksCollectionStateMachine` 自動產生（`scripts/datagen/generate.py`），只保留成功的示範。
資料是 LeRobot 格式，存放在 `datasets/local/<name>`（沒有放進 git），之後用 `scripts/store.py ingest/verify` 檢查涵蓋範圍，規格見 `my_specs/toy_object_pose.ttl`。

| 版本 | 集數 | 設定 |
|---|---|---|
| v1 | 52 | 助教原本的場景設定 |
| v2 | 106 | 積木初始位置改成評估場景的名目位置；位置範圍 ±5 cm（評估是 ±3 cm）；燈光強度 2500–8000、色溫 3000–6500 K，和評估一致 |
| **v2（補收）** | **175** | 和 v2 完全相同，用 `--resume --seed 905` 再收 94 次嘗試，成功 69 次。注意：`--resume` 時 `--num_demos` 算的是嘗試次數，不是成功次數 |
| v3 | 122 | 在 v2 的基礎上，把綠色積木的抓取點移到重心附近，並用分格排程讓每個積木都涵蓋 9/9 格 |

v2 的收集指令（在 simulator 環境中執行，也就是先 `source scripts/sim_env.sh`）：

```bash
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_demos 150 --device cuda --enable_cameras --headless --record \
  --use_lerobot_recorder --lerobot_dataset_repo_id local/toy-blocks-v2 \
  [--attempt_log outputs/attempts.jsonl]   # 記錄每次嘗試，包含失敗原因
```

v3 用到的選用設定都是環境變數，不設定時就是 v2 的行為：

| 環境變數 | 作用 |
|---|---|
| `TOY_GREEN_GRASP_XY="-0.006,0.0155"` | 綠色積木的抓取點偏移，對準積木重心 |
| `TOY_GREEN_YAW_JITTER="lo,hi"` | 綠色積木抓取角度的隨機範圍 |
| `OBJECT_CELL_SCHEDULE=my_specs/toy_v3b_cell_schedule.json` | 依排程讓每一集的積木落在指定的格子（分格收集） |

## 訓練

```bash
run/train_act.sh local/toy-blocks-v2 toy_act_v2b 80000 --save_freq=10000   # 最佳是 outputs/train/toy_act_v2b/checkpoints/060000
```

使用 LeRobot 0.4.4 的 ACT 預設值，只改了 `chunk_size=100`、`n_action_steps=100`：

- 模型：ResNet18 backbone（ImageNet 預訓練）、`dim_model` 512、4 層 encoder、1 層 decoder、VAE。總參數 51.7M，推論時約 34M。
- 輸入：手臂關節狀態，加上 `wrist`、`front` 兩個相機。
- 訓練：batch 8、AdamW、lr 1e-5、沒有影像資料增強。60k 步在 175 集上大約是 1.1 個 epoch（106 集時約 1.9）。
- 速度：RTX 3060 12 GB 約 3.5 步/秒，使用約 4.7 GB VRAM，60k 步大約 4.8 小時。

## 評估

```bash
run/rollout_act.sh toy_act_v2b 30 060000 --rerender_on_reset 2 \
  --seed 42 --video_dir outputs/videos/v2b_60k_s42
```

`--video_dir` 會為每一集輸出 front 和 wrist 影片，並寫出每個積木的結果 `blocks.jsonl`。

### 第一幀 bug（`--rerender_on_reset`）

環境 reset 之後，第一個觀測拿到的相機影像還是 reset 之前的舊畫面。
ACT 會根據這一幀一次輸出 100 步動作，所以開頭約 1.7 秒都照著錯誤的畫面在動。
`--rerender_on_reset N` 會在 reset 後先多渲染 N 次，再把觀測交給 policy。預設值是 0，也就是原本的行為。
官方評分能不能使用這個修正，還在等助教回覆。

## 遇到的問題

1. **綠色積木滑掉（根本原因）：** Bridge.usd 的重心離物體原點約 (−0.6, +1.55) cm。原本的抓取偏移讓手指落在距重心約 2.4 cm 的地方，也就是積木邊緣，抬起時積木會繞著邊緣轉。
   改成 `TOY_GREEN_GRASP_XY="-0.006,0.0155"` 後，state machine 從 15/20 提升到 20/20。
2. **checkpoint 之間成功率跳動很大：** v2 60k 是 27/30，100k 卻只有 20/30。v2b 60k/70k/80k 是 30/24/18。v3 70k 是 20/30，80k 只有 2/30。要逐一評估 checkpoint，不能直接拿最後一個。
3. **v3（新的抓取點）反而變差：** 示範本身沒有問題，但訓練出的模型常在綠色積木旁邊落空。
   目前的推測（未驗證）是：新的抓取點讓積木在 wrist 相機中偏到畫面角落，被手指擋住。
   另外，不要把 v2 和 v3 資料混在一起，兩者的綠色抓取點相差約 2.5 cm，彼此衝突。

4. **Temporal ensembling 在舊模擬器上反而變差：** 每步都推論（`temporal_ensemble_coeff=0.01`、`n_action_steps=1`），v2 60k 從 84/90 掉到 42/90。但在 fix #4 之後的模擬器上結果相反：同一組 v2b 權重開了 ensembling，±5 cm 評估從 69/100 提升到 88/100（見上方說明）。

## 待辦

- fix #4 之後，reset 後重新渲染已經內建，`--rerender_on_reset` 不再需要。
- 在修正後的模擬器上，用 ensembling 重新評估 v2b 的官方評估（目前只測了 ±5 cm）。
