# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-11 17:50，第 12 次對話結束)

**這次做了什麼**：`sorting_test` 檢查全對，使用者看過關鍵畫面 OK (§12.4)；正式錄製 300 eps 已啟動；錄完自動檢查 + 訓練的鏈已排好；rollout 紀錄擴充 (每積木放進哪個箱子、開局顏色) 與資料驗證新軸 Color Assignment 完成並測過 (§12.5)。全部 commit 在本地 `act` (最後 `1917be0` 之後還有本次交接)，未推。Windows clone 仍在 `02cc3fb` (錄製在跑，不要動)。

**正在跑的東西** (setsid 啟動，不要停；一次只能一個 Isaac Sim)：
- 錄製 `sorting_v1` (Windows，seed 3、4 env、300 eps)：17:29 開始，17:50 時 8/300，每輪 (4 eps) 約 8-10 分鐘 → 預估 12-12 04:00-06:00 完成。進度 `grep "Data Usage" /c/pai/adv/gen_cs_v1.log | tail -1`；鏈 `/c/pai/adv/chain_cs_v1.sh`，結束時 `chain_cs_v1.log` 印 `all done`
- `/c/pai/adv/chain_cs_train.sh` (log `/c/pai/adv/chain_cs_train.log`) 正在等錄製 → rsync → `notes/act/raw/advanced/check_sorting.py` (`outputs/check_sorting_v1.log`，最後一行不是 OK 就停) → 訓練 `act_cs_v1` 300k、每 20k checkpoint (`outputs/train_act_cs_v1.log`，約 9-10 小時) → 印 `all done`
- 新對話掛 waiter：`until grep -q "all done" /c/pai/adv/chain_cs_train.log; do sleep 60; done` (run_in_background)

**接下來**：
1. 等鏈。錄完後看 `outputs/check_sorting_v1.log` (含前 75 / 150 集涵蓋幾組顏色)；鏈停下就查原因，報告使用者
2. 資料驗證 sorting_v1 (CPU，可和訓練同時)：spec 已填 `my_specs/color_sorting/*.ttl` (`8e03e80`，在 sorting_test 試跑過，解析正常)。錄完跑 `store.py ingest --dataset datasets/local/sorting_v1`，再 `verify --store stores/sorting_v1 --spec my_specs/color_sorting/object_pose.ttl my_specs/color_sorting/image_augmentation.ttl my_specs/color_sorting/color_assignment.ttl`，結果寫 §12
3. 訓練完：Windows clone pull (runbook 指令)，評估見過 / 保留組合 (te k 0.01、rerender 5、checkpoint 200k / 300k)，log 用 `store.py compare` 依顏色組合分組

**要使用者決定的事** (驗證門檻 12-11 18:00 已定：顏色每色 >= 30、每組 >= 10；位置/光照照 entry)：
- 資料量實驗的資料量 (做法已定：各自從頭練；之後再做)

**馬上會踩到的陷阱**：
- 錄製中不要 pull Windows clone、不要開第二個 Isaac Sim；WSL 跑重測試會拖慢錄製 (本次每輪從 8 分鐘變約 10 分鐘)
- 舊 rollout log 沒有 `object_color` factor，不能用 Color Assignment 軸 compare；評估前 Windows 一定要先 pull
- `rollout.py` progress 的 sorting 欄位是新寫的，只有離線測試 (`tests/test_color_sorting_progress.py`)，第一次真跑先跑 1 輪確認欄位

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
6. 資料驗證工具：Color Assignment 軸 ✔ (§12.5)；sorting_v1 驗證待門檻
7. **正式錄製 300 eps 進行中 ←** → 8. 訓練 act_cs_v1 300k (鏈自動) → 9. 評估三層 → 10. 資料量實驗 (之後)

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
