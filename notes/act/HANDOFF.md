# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-11 17:50，第 12 次對話)

**這次做了什麼**：檢查 `sorting_test` 全部正確 (experiment_log §12.4)，使用者看過關鍵畫面 OK。用 entry 經驗檢查示範靜止段，沒有問題。使用者決定**正式錄製 300 eps，資料量實驗之後再做**。錄製期間擴充了 rollout 紀錄 (放進哪個箱子、顏色) 與資料驗證新軸 Color Assignment (§12.5)。

**正在跑的東西** (都用 setsid 啟動，對話結束不受影響)：
- 正式錄製 `sorting_v1` (Windows，seed 3、4 env、300 eps)，17:29 開始，預估約 10 小時 (12-12 03:30 前後)。鏈 `/c/pai/adv/chain_cs_v1.sh`，log `chain_cs_v1.log`、`gen_cs_v1.log`
- 接在後面的 `/c/pai/adv/chain_cs_train.sh` (log `chain_cs_train.log`，結束印 `all done`)：等錄製 → rsync → `raw/advanced/check_sorting.py` (log `outputs/check_sorting_v1.log`，不是 OK 就停) → 訓練 `act_cs_v1` 300k、每 20k checkpoint (log `outputs/train_act_cs_v1.log`，約 9-10 小時，預估 12-12 中午後)
- 新對話用 waiter 等：`until grep -q "all done" /c/pai/adv/chain_cs_train.log; do sleep 60; done`

**接下來**：
1. 錄完 (鏈自動做 rsync、檢查、訓練)：看 `outputs/check_sorting_v1.log` (含前 75 / 150 集涵蓋幾組顏色，資料量實驗用)；鏈停下就查原因
2. 資料驗證 (Color Assignment 軸已完成，§12.5)：跟使用者確認門檻後填 `my_specs/color_sorting/{object_pose,image_augmentation,color_assignment}.ttl`，`store.py ingest` + `verify` sorting_v1 (CPU，可和訓練同時)
3. 評估前：Windows clone 要 pull (`db2123f` 起 rollout.py 記錄 placed_in / 顏色)；訓練完評估見過 / 保留組合 (te k 0.01，checkpoint 200k / 300k)，compare 用 Color Assignment 軸分組

**使用者已決定**：訓練 300k (300 eps 約 72.8 萬幀，batch 8 → 約 3.3 epoch；entry act_v6 3.55 epoch，epoch 太少會訓練不足 §9.15/9.17)，每 20k 存 checkpoint

**entry 經驗對照 (後續步驟要守)**：
- 示範不能有長靜止段 (§10.15-10.16) → 已檢查 OK
- 評估：te k 0.01 為主、rerender 5 (預設)、換多個評估 seed 才算新情境 (§10.21-10.23)；比較用 Wilson CI / Fisher；成功率要用約 50 個不同情境
- 4 env rollout 不能和訓練同時跑；背景鏈用 setsid nohup
- 失敗分析先看第一個失敗的物件與夾取時的 hand-obj 偏移 (§10.17-10.18)；新形狀的夾取容忍度尚未測，若某形狀常夾空，用 `make_tolerance_cmds.py` 式的偏移測試找方向

**馬上會踩到的陷阱**：
- 舊的 rollout log 沒有 `object_color` factor，不能用 Color Assignment 軸 compare
- 從 checkpoint 換更多資料接續練，LeRobot 用哪個參數、正規化統計會不會變，還沒查證 (資料量實驗才需要)

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。Entry level 小組用 ACT 沒問題 (我們負責 ACT)
- Advanced level (spec §2.2)：自訂任務、環境、評估；**不可重用 entry level 的 USD** (物件已自製)；需寄 proposal 給助教核准 (組上是否已寄：未知，問過沒回)

### Entry level 結論 (細節 experiment_log §10-11)
- 最佳 act_v6 (198 eps，200k) + temporal ensembling k 0.01：4 個評估 seed 共 200/200 (CI [98.1, 100])；act_v4 te 167/200。關鍵是 green 夾取目標往 -x 0.6 cm (§10.18-10.20)
- 已推到組上 fork 分支 `ACT-Eric` (只在使用者要求時推)；權重 207 MB 未上傳 (建議 GitHub Release，使用者未決定)

### Advanced 題目 (使用者 12-11 定)
- 三種形狀 bridge / cylinder / triangle，6 色 (紅黃綠青藍紫) 每輪抽 3 色不重複分給積木；3 個箱子位置固定、顏色是同 3 色另外隨機排；放進同色箱子。以後可能改完全隨機顏色
- 先只做 ACT；組員 SmolVLA 之後再說。示範資料共用，任務文字寫出顏色
- 不開新分支，在本地 `act` commit、不推

### 實作 (細節 experiment_log §12.2)
- 物件：`packages/simulator/assets/objects/color_sorting/` (腳本 `scripts/assets/make_color_sorting_assets.py`)；箱子 13 x 13 x 6 cm，`bin_1/2/3` 在 (3.02, 0.67/0.83/0.99)
- 任務 `HCIS-ToyBlocksColorSorting-SingleArm-v0` (`tasks/toy_blocks_color_sorting/`)；顏色狀態 `env.sorting_target_bin` 等 (`sorting.py`)；錄製用訓練 16 組顏色、位置 ±5 cm
- 保留組合 `sorting.HELDOUT_COLOR_SETS` (紅黃青、紅藍紫、黃綠紫、綠青藍)：每色、每個配對在訓練集仍出現 (每色 8 組，每配對 3-4 組)
- State machine `datagen/state_machine/toy_blocks_color_sorting.py`：依形狀固定順序抓，放到目標箱子；v6 設計 + lower 100 步、70 步線性下降 (原 50 步會掉在牆上)

### 流程 (← 現在位置)
1. 自製物件 ✔ 2. 新任務 ✔ 3. 畫面確認 ✔ 4. state machine + 診斷 ✔ (cs5 16/16、cs6 32/32，`raw/advanced/`)
5. 錄製測試 ✔ 8/8、檢查 + 使用者確認畫面 ✔ → **正式錄製 300 eps 進行中 ←**
6. 資料驗證：新軸 Color Assignment ✔ (§12.5)；sorting_v1 的 spec 門檻待填、待 verify
7. 正式錄製 → 8. 訓練 (每 20k 存 checkpoint) → 9. 評估三層

### 評估設計 (使用者同意的方案)
| 層 | 評估檔 | 測什麼 |
|---|---|---|
| 見過的顏色組合、新位置 | `eval/toy_blocks_color_sorting_eval.py` | 基本能力 |
| 保留的 4 組顏色組合 | `eval/toy_blocks_color_sorting_heldout_eval.py` | 組合泛化 |
| 第 7 種沒看過的顏色 | 尚未做 | 為完全隨機鋪路 (預期 ACT 失敗) |
- 指標：完整成功率 + 每積木抓取成功、放對箱子、放錯箱子、掉在外面；顏色混淆矩陣。比較用 Wilson CI / Fisher (同 entry)

### 決定 / 建議 (仍有效)
- 資料量實驗：建議各自從頭練 75 / 150 / 300 (同步數，例 100k)，每 20k checkpoint 也評估 → 同時得到資料量與訓練長度曲線；接續練 (75→150→300) 會混入訓練順序與總步數，只能當「補資料接續練能否追上」的另一實驗。省時約 3-4 小時，不值得犧牲乾淨度 (待使用者決定)
- 一次只改一個變因；新示範設計先診斷 + 小量測試錄製，給使用者看關鍵畫面再正式錄製
- 使用者睡覺/離開時會授權全自動；長工作排背景鏈，GPU 不要閒著；不再提供資訊的實驗可停

### 陷阱
- 見「最新」與 runbook §6。另：預覽/診斷腳本的手臂關節要依名稱取 (資料裡順序不是 joint1-7)；Windows `.venv-sim` 在 Isaac Sim 啟動前 import 不到 `pxr`
