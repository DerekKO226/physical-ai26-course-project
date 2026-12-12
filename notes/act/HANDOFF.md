# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 22:55，第 13 次對話)

**這次做了什麼**：驗證門檻由使用者決定，spec 在 `my_specs/color_sorting/`。`sorting_v1` 300/300，驗證三軸都 met (§12.6)。`act_cs_v1` 300k 已練完。評估 4 組已跑完 (§12.7)：300k 見過 11/50、保留 10/50；200k 見過 7/50、保留 8/50。**動作接近 100% 都做到 (幾乎都抬起並一箱放一個)，但選箱子約等於亂選** (放對 29-39%，亂選 1/3)，所以見過和保留組合沒有差別。

**正在跑的東西** (使用者 12-12 22:40 選「照建議」：P0 → P1 主線，同時準備 P2)：
- 續訓 act_cs_v1 300k → 600k (pid 2870543，`outputs/train_act_cs_v1_resume600k.log`，預估 12-13 06:40 練完)。原本的 `chain_cs_resume.sh` 已停掉 (只停 bash，訓練程式照跑)，3 組 rollout 評估改成只評 600k 一組
- `/c/pai/adv/chain_cs_next.sh` (log `chain_cs_next.log`)：等訓練程式結束 → rollout 600k 見過組合 50 集 → 錄 P0 驗證集 `sorting_val` 40 集 (seed 5) → rsync + check
- `/c/pai/adv/chain_cs_paired.sh` (log `chain_cs_paired.log`)：等 chain_cs_next → 測試錄製成對資料 `sorting_paired_test` 12 集 (seed 6) → `check_sorting.py --paired` → **等 `/c/pai/adv/GO_PAIRED` 這個檔案出現** (使用者看過測試錄製才建立) → 正式錄製 `sorting_paired_v1` 300 集 (seed 7，約 11 小時) → 檢查 → 從頭訓練 `act_csp_v1` 300k
- 背景 probe：400k / 500k / 600k checkpoint 一出現，就在 sorting_test 上跑 `latent_shortcut.py`
- Windows clone 已 pull 到 `d193e69` (含 P1 程式；repeats=1 時行為不變)

**P1 實作** (`d193e69`)：`layout_repeats` (預設 1)；新 task `HCIS-ToyBlocksColorSorting-Paired-SingleArm-v0` (=3)：每個 env 的積木位置和光照連用 3 集，箱子用拉丁方陣分配 (每個積木在 3 集裡各去一個箱子)，顏色組合每集重抽。`domain_randomization.py` 新增 `reset_objects_apart_layouts` 和 `randomize_light_layouts`；repeats=1 時用原本的函式。測試 `tests/test_paired_layouts.py` (7 個)，全部 174 passed。跑測試要用 `.venv/bin/python -m pytest`，不要用 `make test` (會改套件)

**診斷 (§12.8)**：選箱是死記訓練集。訓練集 71%，沒訓練過的 sorting_test 39-42%

**接下來**：
1. 測試錄製檢查完：看 `layouts by episode count` 是不是 4 組 × 3 集。如果第一組少一集，代表啟動時多 reset 了一次。做關鍵畫面給使用者看 (同一個佈局、3 種顏色)，使用者同意後 `touch /c/pai/adv/GO_PAIRED`
2. P2 (保底) 程式已完成 (`da9cf6f`)：`scripts/advanced/add_sorting_target_state.py` 產生 `datasets/local/sorting_v1_tgt` (state 18 維 = 9 關節 + 每個積木的目標箱子 one-hot，已轉好、已抽查)；rollout 加 `--state_sorting_target`。測試 `tests/test_sorting_target_state.py` 確認兩邊編碼一致，全部 180 passed。**還沒訓練**：訓練 `act_cs_tgt_v1` 300k 用 `--dataset.repo_id=local/sorting_v1_tgt --dataset.root=datasets/local/sorting_v1_tgt`，時程等使用者決定 (可以和 P1 正式錄製同時跑，兩邊都會變慢)；評估時 Windows 要有 `--state_sorting_target`
3. 驗證集錄好後，用 `latent_shortcut.py --root datasets/local/sorting_val` 當離線初篩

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
7. 正式錄製 300 eps ✔ (§12.6) → 8. 訓練 act_cs_v1 300k ✔ → 9. 評估 (見過 / 保留) ✔ (§12.7)：選箱子約等於亂選 → 續訓 600k 進行中；離線診斷是死記 (§12.8) **← 決定 P1 / P2** → 10. 資料量實驗 (之後)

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
