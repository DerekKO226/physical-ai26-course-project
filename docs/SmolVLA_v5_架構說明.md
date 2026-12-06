# Toy Blocks Collection：SmolVLA v5 架構說明

更新日期：2026-12-06

## 摘要

最佳版本 v5 在評估任務中成功 24/50 回合（48%），平均每回合把 2.02 塊（滿分 3 塊）積木放進收納盒。

- **任務**：Franka 單臂在 Isaac Lab 模擬的客廳場景中，依照語言指令把桌上 3 塊玩具積木放進收納盒，每回合限時 60 秒。
- **模型**：SmolVLA，從 `lerobot/smolvla_base` 微調。視覺語言模型（VLM）凍結，只訓練動作模組（action expert）。
- **資料**：兩種自動控制器收集的成功示範，共 310 筆。腳本化 IK 狀態機 116 筆，cuRobo 路徑規劃 194 筆。
- **關鍵做法**：混合兩種示範。兩者失敗的方式互補，混合後的成績明顯高於只用任一種。

| 項目 | 位置 |
| --- | --- |
| 模型權重 | Hugging Face [daniel1688/smolvla-toyblocks-v5](https://huggingface.co/daniel1688/smolvla-toyblocks-v5) |
| 程式碼 | GitHub 課程專案 repo，`smolVLA` 分支 |
| 說明文件 | `docs/smolvla_toyblocks.md` |

## 系統架構

整個流程分成四個階段：收集示範、合併資料、微調模型、評估與分析。

```mermaid
flowchart LR
    subgraph SIM["Isaac Lab 模擬環境（Franka 單臂、客廳場景、3 塊積木 + 收納盒）"]
        IK["IK 狀態機<br/>全程 IK 控制"]
        CU["cuRobo 狀態機<br/>長距離移動由 MotionGen 規劃"]
    end
    IK -->|"成功回合 116 筆"| DS1[("toyblocks-ik")]
    CU -->|"成功回合 186 + 8 筆"| DS2[("toyblocks-curobo<br/>toyblocks-topup")]
    DS1 --> MERGE["merge_datasets.py<br/>合併"]
    DS2 --> MERGE
    MERGE --> ALL[("toyblocks-all<br/>310 筆、609,416 幀")]
    BASE["lerobot/smolvla_base<br/>prepare_base_model.py 改輸入輸出欄位"] --> TRAIN
    ALL --> TRAIN["lerobot-train<br/>VLM 凍結、訓練 action expert<br/>30K 步"]
    TRAIN --> CKPT["v5 checkpoint"]
    CKPT --> EVAL["rollout.py<br/>評估任務 1 環境、50 回合"]
    EVAL --> ANA["analyze_eval.py<br/>成功率與失敗分類"]
```

### 模型輸入與輸出

| 方向 | 內容 |
| --- | --- |
| 輸入：影像 | 手腕相機、前方相機各一張，480×640 |
| 輸入：狀態 | 9 維機器人狀態 |
| 輸入：語言 | 任務指令，以積木名稱或顏色描述 |
| 輸出：動作 | 8 維動作，以動作片段（action chunk）輸出 |

### 程式結構

| 檔案 | 角色 |
| --- | --- |
| `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py` | 收集資料用的任務設定：起始位置範圍、燈光隨機化、指令取樣 |
| `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection_curobo.py` | cuRobo 狀態機：長距離移動用 cuRobo 規劃，避開桌面與盒壁 |
| `scripts/datagen/generate.py` | 收集示範，`--planner ik\|curobo` 選擇狀態機 |
| `scripts/smolvla/collect.sh` | 依序收集 IK、cuRobo、補收資料 |
| `scripts/smolvla/merge_datasets.py` | 合併成訓練資料集 |
| `scripts/smolvla/prepare_base_model.py` | 準備基底模型，只替換輸入輸出欄位 |
| `scripts/smolvla/train.sh` | 微調 |
| `scripts/smolvla/eval.sh` | 評估並產生失敗分析 |
| `scripts/rollout.py` | 執行策略；`ROLLOUT_DIAG=1` 時輸出每回合積木的最終位置 |
| `scripts/smolvla/analyze_eval.py` | 統計成功率、每塊積木的結果與指令類型 |

## 使用的方法

### 示範資料收集

| 項目 | IK 狀態機 | cuRobo 路徑規劃 |
| --- | --- | --- |
| 控制方式 | 腳本化狀態機，全程用 IK 控制器移動手臂 | 長距離移動由 cuRobo `MotionGen` 規劃，避開桌面與盒壁；短距離垂直升降仍用 IK |
| v5 使用筆數 | 116 | 194（186 + 補收 8） |
| 影格數 | 281,300 | 328,116 |
| 單獨訓練時的弱點 | 搬運途中容易掉積木 | 約一半回合手臂沒有動作 |

- 只記錄符合任務成功條件（`toys_in_box`）的回合，每筆示範都是完整成功的示範。
- 錄製頻率 60 Hz。
- 收集時加大起始位置變化（±6 cm），隨機化燈光強度（2000–8500）與色溫（2800–6800 K），涵蓋評估時的條件。
- 指令一半用積木名稱、一半用顏色描述。

### 資料合併

`merge_datasets.py` 直接從原始收集的資料集合併。LeRobot 的 `merge_datasets` 有已知問題：合併後的資料集 metadata 指向 `meta/episodes/.../file-001`，但資料實際都在 `file-000`，所以合併過的資料集不能再拿來合併。

### 訓練設定

- 從 `lerobot/smolvla_base`（revision `d9f33c94`）開始，只把輸入輸出欄位改成符合本資料的格式，預訓練權重不變。
- VLM 凍結，只全量微調 action expert（SmolVLA 預設）。
- 30K 步，batch 32，學習率 1e-4，1K 步 warmup 後 cosine decay。
- 在一張 24 GB GPU 上約 3 小時。

### 評估方式

- 評估任務 `eval/toy_blocks_collection_eval.py`：1 個環境、50 回合、seed 42，每回合限時 60 秒。
- 評估時開啟診斷輸出（`ROLLOUT_DIAG=1`），記錄每回合結束時各積木的位置。
- `analyze_eval.py` 把每塊積木分類為放進盒子、途中掉落或沒被拿起。

## 成果

v5 在 50 回合中成功 24 回合（48%，95% 信賴區間約 34–62%），平均放進 2.02 塊（標準誤 0.16）。

| 每回合結果 | 回合數 |
| --- | --- |
| 3 塊全部放進（成功） | 24 |
| 放進 2 塊 | 10 |
| 放進 1 塊 | 9 |
| 一塊都沒放進 | 7 |

| 積木 | 主要結果 |
| --- | --- |
| 綠色 | 41 回合放進盒子，最穩定 |
| 藍色 | 16 回合在搬往盒子途中掉落 |
| 紅色（通常最後一塊） | 19 回合完全沒被拿起，是最主要的失敗 |

- 用積木名稱和顏色下指令，成功率差不多（13/28 與 11/22）。
- 同樣的訓練設定下，只用 cuRobo 示範的版本平均 0.56 塊，只用 IK 的 0.96 塊，混合後的 v5 為 1.53 塊（三者都在 3 環境下評估）。混合兩種示範是 v5 成績最主要的來源。

## 限制

- **評估回合數有限**：50 回合的成功率信賴區間約 ±14 個百分點。
- **環境數影響成績**：同一個 v5 模型用 3 個環境同時評估時，成功率降到 33%（平均 1.53 塊）。環境 0 的表現接近 1 環境，環境 1、2 明顯較差。可能原因是每個環境各自產生一個 `DomeLight`，多環境時整個場景比訓練資料更亮，但尚未證實。比較時只用相同環境數的結果，正式成績以 1 環境為準。
- **失敗集中在夾取**：藍色積木常在搬運途中掉落，紅色積木常沒被拿起。成功率要再提升，需要從示範的夾取品質著手，例如夾緊後停留更久、抬起更慢，或加入掉落後重新夾取的示範。

## 重現步驟

```bash
# 1. 收集示範（cuRobo 需要在 .venv-sim 安裝 nvidia-curobo 0.7.8）
bash scripts/smolvla/collect.sh ik
bash scripts/smolvla/collect.sh curobo
bash scripts/smolvla/collect.sh topup

# 2. 合併成訓練資料集 toyblocks-all（310 筆）
uv run python scripts/smolvla/merge_datasets.py

# 3. 從 smolvla_base 微調（第一次執行會先準備 models/smolvla_base_toyblocks）
bash scripts/smolvla/train.sh toyblocks-all v5

# 4. 評估：1 環境、50 回合，並產生失敗分析
bash scripts/smolvla/eval.sh outputs/train/smolvla_toyblocks_v5/checkpoints/last
```

直接使用已訓練好的模型：

```bash
hf download daniel1688/smolvla-toyblocks-v5 --local-dir outputs/train/smolvla_toyblocks_v5/checkpoints/last/pretrained_model
```
