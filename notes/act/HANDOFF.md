# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 18:45，第 13 次對話)

**這次做了什麼**：驗證門檻由使用者決定，spec 在 `my_specs/color_sorting/`。`sorting_v1` 300/300，驗證三軸都 met (§12.6)。`act_cs_v1` 300k 已練完。評估 4 組已跑完 (§12.7)：300k 見過 11/50、保留 10/50；200k 見過 7/50、保留 8/50。**動作接近 100% 都做到 (幾乎都抬起並一箱放一個)，但選箱子約等於亂選** (放對 29-39%，亂選 1/3)，所以見過和保留組合沒有差別。

**正在跑的東西**：
- 使用者 12-12 18:50 選了「續訓到 600k」。鏈 `/c/pai/adv/chain_cs_resume.sh` (副本 `raw/advanced/`；log `/c/pai/adv/chain_cs_resume.log`)，19:36 開始：從 300k 續訓到 600k (`outputs/train_act_cs_v1_resume600k.log`，同一個目錄 `outputs/train/act_cs_v1`；已確認從 step 300K、epoch 3.30 接續；進度條顯示的是剩餘步數)，約 10 小時 → 600k / 500k / 400k 只評估見過組合 (te k 0.01，每組 50 集，約 3 小時)。預估 12-13 09:00 左右跑完，結束時印 `all done`
- 背景 waiter：等 `chain_cs_resume.log`

**接下來**：
1. 評估完：`sorting_breakdown.py` 比較 200k-600k 的放對比例 (亂選是 1/3)，寫 §12.8。選箱明顯變好時，再評估最好那個 checkpoint 的保留組合；沒有變好就確定不是訓練不夠，回頭找使用者討論其他選項 (把顏色資訊給 policy、加資料、診斷影像)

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
7. 正式錄製 300 eps ✔ (§12.6) → 8. 訓練 act_cs_v1 300k ✔ → 9. 評估 (見過 / 保留) ✔ (§12.7)：選箱子約等於亂選 **← 決定改進方向** → 10. 資料量實驗 (之後)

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
