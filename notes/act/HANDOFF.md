# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 14:32，第 13 次對話)

**這次做了什麼**：驗證門檻由使用者決定，spec 在 `my_specs/color_sorting/`。`sorting_v1` 300/300，check OK，驗證三軸都 met (§12.6)。`act_cs_v1` 300k 在 14:22 練完 (loss 0.023；前段因 Windows 開遊戲變慢，關掉後回到 9 steps/s)。Windows clone 已 pull 到 `5272206`，checkpoint 複製到 Windows 的 `outputs/train/act_cs_v1_{200k,300k}_te` (te k 0.01)。冒煙測試 1 集 (`outputs/rollout/20261212-142556.jsonl`)：progress 和 factors 欄位都正確。結果 0/1：三個都抬起，cylinder 放對，bridge 和 triangle 互放錯箱。**注意 `--eval_rounds` 是集數，不是輪數**。

**正在跑的東西**：
- 評估鏈 `/c/pai/adv/chain_cs_eval.sh` (副本 `raw/advanced/`；log `/c/pai/adv/chain_cs_eval.log`)，14:30 開始：300k seen → 300k heldout → 200k seen → 200k heldout，每組 50 集、seed 42。各組 log 在 `/c/pai/adv/cs_v1_*_s42.log`，結束時印 `all done`
- 背景 waiter：等 `chain_cs_eval.log` 出現 `all done`

**接下來**：
1. 評估完：把各組 jsonl rsync 到 WSL，彙整每個積木 抬起 / 放對 / 放錯 / 掉外面、顏色混淆矩陣、Wilson CI。`store.py compare --store stores/sorting_v1 --spec my_specs/color_sorting/*.ttl --rollout-log <jsonl>` (跑完刪 findings)。結果寫 §12.7
2. 失敗如果主要是放錯箱：policy 可能沒有照顏色決定目標。先看放錯是不是有固定模式 (例如照示範的順序或位置放)，再提改進方向，問使用者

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
7. 正式錄製 300 eps ✔ (§12.6) → 8. 訓練 act_cs_v1 300k ✔ → 9. **評估 (見過 / 保留) 進行中 ←** → 10. 資料量實驗 (之後)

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
