# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 22:55，第 13 次對話結束)

**這次做了什麼**：act_cs_v1 評估 (§12.7)：動作接近 100%，但選箱子約等於亂選 (300k 見過 11/50、保留 10/50)。離線診斷 (§12.8)：是**死記訓練集** (訓練集上選對 71%，沒訓練過的 sorting_test 只有 39-42%，100k-300k 都一樣)，不是 latent 捷徑。使用者 22:40 選「照建議」：P0 驗證集 → P1 成對資料 (主線)，同時準備 P2 保底。P1、P2 程式都寫好並測過 (180 passed)，commit 在本地 `act` (最後 `a7d0a25`)，沒有推。Windows clone 在 `d193e69` (含 P1；P2 的 rollout 改動還沒 pull)。

**正在跑的東西** (12-13 04:15 改寫；都用 setsid 啟動，不要停；一次只能一個 Isaac Sim)：
- act_cs_v1 在 532k 崩潰 (12-13 04:09，另一個專案 Edge-AI/Hackathon 的 grader.py 占了 GPU，§12.9)。chain_cs_next / chain_cs_paired 都已停
- `/c/pai/adv/chain_cs_recover.sh` (log `chain_cs_recover.log`，原始檔 `notes/act/raw/advanced/`)：從 520k 續訓到 600k (log `outputs/train_act_cs_v1_resume600k_b.log`，崩潰會自動重試) → rollout 600k → 錄 sorting_val → 錄 sorting_paired_test + check → 啟動 P2 `run_cst.sh` (log `run_cst.log`、`outputs/train_act_cst_v1.log`) → 等 GO_PAIRED → 暫停 P2 (有 `/c/pai/adv/P2_KEEP` 就不停) → 錄 sorting_paired_v1 → check → 續訓 P2 + 訓練 act_csp_v1。每步前 `gpu_wait.sh` 等 VRAM
- probe 400k / 500k / 600k = 39% / 40% / 34% (§12.9)，已完成；act_cs_v1 600k 07:06 練完

**接下來** (12-14 16:50)：
1. 助教 12-14 公告的修正已 merge 到本地 act (`81e3eae`，§12.13)。之前所有 rollout 數字作廢 (entry 200/200 也是)，不用重錄、不用重訓
2. 正在跑 `/c/pai/adv/chain_eval_fixed.sh` (log `chain_eval_fixed.log`)：control check → csp/cs/cst seen → entry act_v6 te 4 seeds → csp/cs/cst heldout，約 12-15 04:00 完成。結果用 `sorting_breakdown.py` 寫 §12.14；並比對各模型 rollout log 的每集 factors 是否完全相同 (確認 seeding 修正生效)
3. **還沒問的事**：組上 fork 的 `main` / `ACT-Eric` 要不要 push (會影響組員 SmolVLA)；資料量實驗的資料量

**使用者 12-12 23:00 回覆**：
- P1 正式錄製要等他看過關鍵畫面：測試錄製檢查通過後，跑 `notes/act/raw/advanced/paired_keyframes.py datasets/local/sorting_paired_test --out notes/act/raw/advanced/csp_test` (每個佈局一張 JPG，3 列 = 3 集)，給他看並說明要看什麼，他同意後才 `touch /c/pai/adv/GO_PAIRED`
- P2 和 P1 同時跑 (照我建議)：但 4 env 錄製 + 訓練 VRAM 放不下，改成等 GO_PAIRED 時跑 P2、錄製時暫停，**要向使用者說明並問要不要改** (P2_KEEP 可以保持同時跑)。chain_cst_train.sh 已停
- 還沒定：資料量實驗的資料量 (之後)

**馬上會踩到的陷阱**：
- waiter 的指令列不要同時含 `lerobot-train` 和 `act_cst_v1`：chain_cs_recover 暫停 P2 用 `pkill -f "lerobot-train.*act_cst_v1"`，會連 waiter 一起殺 (12-13 17:40 發生過，無害)
- 訓練中跑 store.py 和 pytest 要用 `.venv/bin/python`；`uv run` 和 `make test` 會改動套件
- P2 評估前 Windows 要先 pull (`--state_sorting_target` 在 `da9cf6f` 之後)，rollout 要加這個旗標；`--eval_rounds` 是集數不是輪數
- 不要停任何一個 chain 或訓練程式；Windows 上別人開的程式 (例如遊戲) 會拖慢訓練，不要關，告訴使用者

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功條件 + 評估條件、自製環境、改 pipeline、擴充 ontology 資料驗證並驗證資料集
- Entry 結論：act_v6 + te k 0.01，4 個 seed 200/200 (experiment_log §10-11)；已推到組上 fork 分支 `ACT-Eric`

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每集抽 3 色；3 個箱子位置固定、顏色另排；放進同色箱子。保留 4 組顏色組合 (`sorting.HELDOUT_COLOR_SETS`) 不進示範。只做 ACT；本地 `act` commit 不推。每集 2425 幀 (§12.2-12.4)

### 流程 (← 現在位置)
1-7. 任務、state machine、測試錄製、驗證工具、sorting_v1 300 集 ✔ (§12.2-12.6；資料驗證三軸都 met，門檻 `my_specs/color_sorting/`)
8-9. act_cs_v1 300k 訓練 + 評估 ✔ (§12.7)：選箱約等於亂選 → 離線診斷是死記 (§12.8)
10. **改善 ←**：600k 續訓 (使用者 12-12 18:50 選；預期沒用) → P0 驗證集 → P1 成對資料 (主線) / P2 目標箱子狀態 (保底)
11. 評估三層、資料量實驗 (之後)

### 改善方案 (使用者 12-12 22:40 同意「照建議」)
| | 做法 | 檔案 | 狀態 |
|---|---|---|---|
| P0 | 驗證集 40 集 + 離線 probe (約 10 分鐘取代 4 小時 rollout 初篩) | `raw/advanced/latent_shortcut.py` | 鏈排好 |
| P1 | 同一佈局 (位置 + 光照) 錄 3 集，箱子拉丁方陣，逼 policy 看顏色。總數 300 集 = 100 佈局，和 v1 只差這一個變因 | task `HCIS-ToyBlocksColorSorting-Paired-SingleArm-v0` (`layout_repeats=3`)；`domain_randomization.py` 的 `*_layouts`；`tests/test_paired_layouts.py` | 測試錄製排好，正式錄製等 GO_PAIRED |
| P2 | 把每個積木的目標箱子 one-hot (9 維) 接在 state 後面。成功率應接近 entry，但繞過了比對顏色，保留組合會變得沒意義 | `scripts/advanced/add_sorting_target_state.py` → `datasets/local/sorting_v1_tgt`；rollout `--state_sorting_target`；`tests/test_sorting_target_state.py` | 資料已轉好，還沒訓練 |
| P3 | 只用空間增強 (不能用 hue / saturation) | - | 不優先 |

### 評估設計 (使用者同意)
- 見過組合 `eval/toy_blocks_color_sorting_eval.py`；保留組合 `eval/toy_blocks_color_sorting_heldout_eval.py`；第 7 種顏色還沒做
- 設定：te k 0.01 (config `temporal_ensemble_coeff`、`n_action_steps=1`)、rerender 5、seed 42、4 env、50 集
- 指標：成功率 (Wilson CI) + 每個積木 抬起 / 放對 / 放錯 / 沒進箱，放對比例和亂選 1/3 比 (`raw/advanced/sorting_breakdown.py`)；`store.py compare --spec my_specs/color_sorting/color_assignment.ttl` 依顏色組合分組

### 重要數字
- act_cs_v1：300k 見過 11/50、保留 10/50，放對 39% / 38%；200k 7/50、8/50 (§12.7，`outputs/rollout/cs_v1/*.jsonl`)
- probe：訓練集 71%，sorting_test 300k / 200k / 100k 39% / 40% / 42%；L1 0.016 vs 0.097；|mu| 約 0.003 (§12.8，`outputs/latent/*.npz`)
- 訓練速度約 8-9 steps/s (300k 約 10 小時)；錄製約 28 集/小時 (§12.6)

### 決定 (仍有效)
- 300 集、300k、每 20k 存 checkpoint；資料驗證用新增的 Color Assignment 軸；門檻：每色 >= 30、每組 >= 10，位置和光照照 entry (使用者 12-11)
- 資料量實驗：各自從頭練，資料量之後再定
- 一次只改一個變因；新示範要先測試錄製並給使用者看；每一步都對照 entry 的經驗 (§9-11)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；不再提供資訊的實驗可以停 (要先問)

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin、不能邊 rollout 邊訓練)；改 .sh 不能改正在跑的，要另起一條鏈
- 舊 rollout log 沒有 `object_color` factor；位置驗證的 WARNING 是示範 ±5 cm 超出評估 ±3 cm，屬正常
- LeRobot 預設影像增強含 hue / saturation，用在本任務會破壞顏色線索
