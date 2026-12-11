# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 04:50，第 13 次對話，使用者 /away)

**這次做了什麼**：使用者定了驗證門檻 (顏色每色 >= 30、每組 >= 10；位置/光照照 entry)，spec 填在 `my_specs/color_sorting/*.ttl`。`sorting_v1` 錄完 300/300 (04:24)，check OK，資料驗證三軸都 met，詳見 experiment_log §12.6。commit 都在本地 `act` 上，沒有推。Windows clone 仍在 `02cc3fb`。

**正在跑的東西**：
- 訓練 `act_cs_v1` 300k，04:25 開始 (`outputs/train_act_cs_v1.log`，每 20k 存 checkpoint，鏈 `/c/pai/adv/chain_cs_train.sh` 結束時印 `all done`)。**速度約 3.5 steps/s，只有 entry 的一半**：原因是 Windows 開著遊戲 PathOfExile.exe，佔 GPU 3D 約 56%。不是我們開的，不要關，要告訴使用者。照此速度約 12-13 04:00 完成；遊戲關掉後總長約 9-10 小時
- 背景 waiter：等 `chain_cs_train.log` 出現 `all done`

**接下來**：
1. 等訓練。Isaac Sim 這時可以開，但邊訓練邊 rollout 會互相拖慢 (runbook §6)，所以評估等訓練完再做
2. 訓練完：Windows clone pull (runbook 指令；要先 pull，舊 code 沒有 `object_color` factor)，再評估見過組合和保留組合 (te k 0.01、rerender 5、checkpoint 200k / 300k)。`rollout.py` 的 sorting progress 欄位第一次真跑，先跑 1 輪確認欄位。log 用 `store.py compare --spec my_specs/color_sorting/...` 依顏色組合分組
3. 跑 store.py 時，訓練中用 `.venv/bin/python`，不要用 `uv run`：`uv run` 會同步套件 (曾重裝 2 個)

**要使用者決定的事**：
- 資料量實驗的資料量 (做法已定：各自從頭練；之後再做)

**馬上會踩到的陷阱**：
- 舊 rollout log 沒有 `object_color` factor，不能用 Color Assignment 軸 compare
- 位置驗證會有 544+ 行 WARNING：示範 ±5 cm 超出評估範圍 ±3 cm，屬正常

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功條件 + 評估條件、自製環境 (不可重用 entry USD)、改 pipeline、**擴充 ontology 資料驗證並驗證資料集** (要求 4)。proposal 是否已寄助教：未知

### Entry level 結論 (experiment_log §10-11)
- 最佳 act_v6 (198 eps，200k，batch 8 = 3.55 epoch) + te k 0.01：4 個評估 seed 200/200 (CI [98.1, 100])；act_v4 te 167/200。關鍵：去掉示範靜止段 (§10.15-16)、green 夾取目標 -x 0.6 cm (§10.18-20)
- 已推到組上 fork 分支 `ACT-Eric` (只在使用者要求時推)；權重未上傳

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每輪抽 3 色給積木；3 箱子位置固定、同 3 色另排；放進同色箱子。保留 4 組顏色 (`sorting.HELDOUT_COLOR_SETS`) 不進示範。先只做 ACT；在本地 `act` commit 不推
- 實作細節 §12.2；state machine 診斷 §12.3 (cs6 32/32)；每集 2425 幀 = 40.4 s

### 流程 (← 現在位置)
1-4. 物件、任務、畫面、state machine ✔ 5. 測試錄製 + 使用者確認 ✔ (§12.4)
6. 資料驗證工具：Color Assignment 軸 ✔ (§12.5)；sorting_v1 驗證三軸都 met ✔ (§12.6)
7. 正式錄製 300 eps ✔ (§12.6) → 8. **訓練 act_cs_v1 300k 進行中 ←** → 9. 評估三層 → 10. 資料量實驗 (之後)

### 評估設計 (使用者同意)
| 層 | 評估檔 | 測什麼 |
|---|---|---|
| 見過的顏色組合、新位置 | `eval/toy_blocks_color_sorting_eval.py` | 基本能力 |
| 保留的 4 組 | `eval/toy_blocks_color_sorting_heldout_eval.py` | 組合泛化 |
| 第 7 種顏色 | 尚未做 | 為完全隨機鋪路 |
- 指標：完整成功率 + 每積木 抬起 / 放對 / 放錯 / 掉外面 (rollout progress `placed_in`、`target_bin`、`lift_m`、`block_colors`)、顏色混淆矩陣；Wilson CI / Fisher；約 50 個不同情境，換多個 seed (§10.21)

### 決定 (仍有效)
- 正式錄製 300 eps (seed 3)；訓練 300k (300 eps 約 72.8 萬幀 → 約 3.3 epoch)，每 20k checkpoint (使用者 12-11)
- 資料驗證用新增軸 (不是擴充 object_property)；STAR-Gen 對應 V-OBJ 因子，但本任務顏色影響行為，ontology 已註明
- 資料量實驗：各自從頭練 (同步數)，資料量之後再定；接續練只當另一實驗
- 每步對照 entry 經驗 (`experiment_log` §9-11)；一次只改一個變因；新示範先診斷 + 測試錄製給使用者看
- 使用者睡覺/離開時授權全自動；GPU 不閒置；不再提供資訊的實驗可停

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin、不能邊 rollout 邊訓練)；手臂關節依名稱取；Windows `.venv-sim` 啟動前 import 不到 `pxr`
- 從 checkpoint 換資料接續練的 LeRobot 參數與正規化統計未查證 (資料量實驗才需要)
