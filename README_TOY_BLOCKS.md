# Toy Blocks Collection：ACT 實驗紀錄

本 branch（`toy-blocks-v2`）是我們在 **Toy Blocks Collection** 任務（`HCIS-ToyBlocksCollection-SingleArm-v0`）上的進度：
用助教提供的 state machine 收示範資料，訓練 LeRobot ACT，再用 `eval/toy_blocks_collection_eval.py` 評估。
原專案說明見 [README.md](README.md)。

## 目前最佳結果

**ACT，`local/toy-blocks-v2`（106 集），訓練 60k 步。**
公開評估場景，每個 seed 跑 30 集，全部開啟第一幀修正（`--rerender_on_reset 2`）：

| 評估 seed | 成功 | 成功率 |
|---|---|---|
| 42 | 27/30 | 90% |
| 7 | 30/30 | 100% |
| 123 | 27/30 | 90% |
| **合計** | **84/90** | **93.3%**（Wilson 95% CI 約 86–97%） |

- 成功的定義是三個積木都在箱子內。
- 60k 這個 checkpoint 是根據 seed 42 的結果挑的。seed 7 和 123 沒有參與挑選，兩者合計 57/60。
- 6 次失敗都是同一種：**綠色積木（Bridge）被夾起後在夾爪裡轉動或滑掉**。
- 評估 seed 和收集資料的 seed 不重疊。v1、v2 收集時用時間當 seed。
- **尚未測試：** 關掉第一幀修正（`--rerender_on_reset 0`，也就是預設值）後成功率會變多少。

### 所有評估過的模型

| 模型 | 資料 | seed 42 | seed 7 | seed 123 | 備註 |
|---|---|---|---|---|---|
| v1 | toy-blocks-v1（52 集） | 0/30 | | | 初始位置、燈光和評估場景不一致 |
| v2 30k | toy-blocks-v2 | 0/30 | | | 訓練不足 |
| **v2 60k** | toy-blocks-v2 | **27/30** | **30/30** | **27/30** | **最佳** |
| v2 100k | toy-blocks-v2 | 20/30 | | | 失敗都在紅色積木沒抓到 |
| v3ft 30k | 從 v2 60k 開始，用 v3 fine-tune | 0/16 | | | 夾爪落在新舊兩個抓取點中間 |
| v3 70k | toy-blocks-v3（122 集），從頭訓練 | 20/30 | 16/30 | 17/30 | 53/90，比 v2 差 |
| v3 80k | toy-blocks-v3 | 2/30 | | | |

## 資料怎麼收

示範動作由助教的 `ToyBlocksCollectionStateMachine` 自動產生（`scripts/datagen/generate.py`），只保留成功的示範。
資料是 LeRobot 格式，存放在 `datasets/local/<name>`（沒有放進 git），之後用 `scripts/store.py ingest/verify` 檢查涵蓋範圍，規格見 `my_specs/toy_object_pose.ttl`。

| 版本 | 集數 | 設定 |
|---|---|---|
| v1 | 52 | 助教原本的場景設定 |
| **v2** | **106** | 積木初始位置改成評估場景的名目位置；位置範圍 ±5 cm（評估是 ±3 cm）；燈光強度 2500–8000、色溫 3000–6500 K，和評估一致 |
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
run/train_act.sh local/toy-blocks-v2 toy_act_v2 60000   # 輸出在 outputs/train/toy_act_v2/checkpoints/060000
```

使用 LeRobot 0.4.4 的 ACT 預設值，只改了 `chunk_size=100`、`n_action_steps=100`：

- 模型：ResNet18 backbone（ImageNet 預訓練）、`dim_model` 512、4 層 encoder、1 層 decoder、VAE。總參數 51.7M，推論時約 34M。
- 輸入：手臂關節狀態，加上 `wrist`、`front` 兩個相機。
- 訓練：batch 8、AdamW、lr 1e-5、沒有影像資料增強。60k 步大約是 1.9 個 epoch。
- 速度：RTX 3060 12 GB 約 3.5 步/秒，使用約 4.7 GB VRAM，60k 步大約 4.8 小時。

## 評估

```bash
run/rollout_act.sh toy_act_v2 30 060000 --task=eval/toy_blocks_collection_eval.py \
  --rerender_on_reset 2 --seed 42 --video_dir outputs/videos/v2_60k_s42
```

`--video_dir` 會為每一集輸出 front 和 wrist 影片，並寫出每個積木的結果 `blocks.jsonl`。

### 第一幀 bug（`--rerender_on_reset`）

環境 reset 之後，第一個觀測拿到的相機影像還是 reset 之前的舊畫面。
ACT 會根據這一幀一次輸出 100 步動作，所以開頭約 1.7 秒都照著錯誤的畫面在動。
`--rerender_on_reset N` 會在 reset 後先多渲染 N 次，再把觀測交給 policy。預設值是 0，也就是原本的行為。
在 Cup Stacking 上，修正前成功 8/50，修正後 29/50。
官方評分能不能使用這個修正，還在等助教回覆。

## 遇到的問題

1. **綠色積木滑掉（根本原因）：** Bridge.usd 的重心離物體原點約 (−0.6, +1.55) cm。原本的抓取偏移讓手指落在距重心約 2.4 cm 的地方，也就是積木邊緣，抬起時積木會繞著邊緣轉。
   改成 `TOY_GREEN_GRASP_XY="-0.006,0.0155"` 後，state machine 從 15/20 提升到 20/20。
2. **checkpoint 之間成功率跳動很大：** v2 60k 是 27/30，100k 卻只有 20/30。v3 70k 是 20/30，80k 只有 2/30。要逐一評估 checkpoint，不能直接拿最後一個。
3. **v3（新的抓取點）反而變差：** 示範本身沒有問題，但訓練出的模型常在綠色積木旁邊落空。
   目前的推測（未驗證）是：新的抓取點讓積木在 wrist 相機中偏到畫面角落，被手指擋住。
   另外，不要把 v2 和 v3 資料混在一起，兩者的綠色抓取點相差約 2.5 cm，彼此衝突。

## 進行中

- **Temporal ensembling：** 每步都推論，`temporal_ensemble_coeff=0.01`、`n_action_steps=1`，不需要重新訓練。用 v2 60k 測試 seed 42、7、123，以及關掉第一幀修正的情況。
  之前在 Cup Stacking 上試過：改用 ensembling 後成功 8/10，不用時是 7/20。
- **v2 收法補到 200 集**，從頭訓練 80k 步，每 10k 存一次，再做多個 seed 的評估。
