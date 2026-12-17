# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 12:10，第 24 次對話結束)

**狀態**：使用者 03:09 去睡，原話「我要睡覺了，請你自動做下去」(push 除外)。proposal 設定的主模型 v1 訓練完，測試跑到一半；發現同色會失敗，改進版 v2 已排進鏈。細節 experiment_log §12.26-12.27。

**這次做的**：
- `matching_v1` 180/180 集錄完 (commit `30bc5a8`)，ontology 三軸都 met；靜止門檻 30 → 40 幀 (9 集懸停結尾停 32-39 幀，我決定的，seen 測試最長停 0.28 s，沒有卡住)
- v1 (`act_cm_match_v1`，200k) 測試：**seen 50/50、novel 49/50**；same2 前 12 集 0/12 (還在跑)
- 同色失敗的原因：已看的 4 集 matcher 全讀對，是 ACT 不照目標走，照「一箱一個」放
- v2 = v1 + 40k 步，`--decouple 0.8 --counterfactual 0.5` (訓練時隨機換持有積木的目標，並換上真的走去那箱的示範動作)；單元測試和 CPU 3 步試跑通過，**效果還沒驗證**
- 報告英文初稿 `notes/act/report_draft.md` (未完成處標 `[TBD]`)

**正在跑** (setsid，不要停；看 `pgrep -af '^/bin/bash /c/pai/adv/chain_cm'`)：
1. `chain_cm_train.sh` (log `/c/pai/adv/chain_cm_train.log`)：v1 same2 (估 12:55)、same1 (估 14:00)。same1 一結束，下面的鏈會自動把它停掉，這是預期的
2. `chain_cm_v2.sh` (log `/c/pai/adv/chain_cm_v2.log`，完成 = `chain_cm_v2 finished`)：v2 訓練 (估 14:00-15:30，log `outputs/train_act_cm_match_v2.log`) → `cm_match2_{same2,same1}_s7` 各 12 集 → `cm_match2_{seen,novel,same2,same1}_s42` (估 18:30) → 對照 `act_cm_plain_v1` 200k (估 12-18 01:00) → `cm_plain_*_s42` (估 04:00-05:30)

**接下來**：
1. 重新接上背景監測 (舊 session 的等待不會通知新的)：`until grep -q 'end <名>' <鏈 log> || 鏈不在; do sleep 20; done`，用 run_in_background
2. 每組測試完：`notes/act/raw/advanced/collect_result.sh <名>` → `proposal_metrics.py` (報告表格) → `episodes_brief.py` (每集 目標 / matcher / 放置)；寫進 experiment_log §12.27 和報告 §4.4
3. v2 有 10k / 20k 存檔時，用 CPU 跑 `target_obedience.py <存檔>/pretrained_model 8` (約 4 分鐘)，看「held block shares its box」照目標走的比例有沒有從 64 / 53 / 36% 明顯上升；開發場景 seed 7 再確認一次
4. v2 同色仍失敗：先看是哪個積木、走去哪裡，再決定加長訓練或調高比例；seen / novel 若退步也要記錄
5. 對照組完成後逐集配對比較 (`paired_stats.py`)；`store.py compare`；報告補 v2、圖和 `[TBD]`

**要使用者決定的**：要不要 push。另外要告訴使用者：門檻放寬、加做 v2 讓整體晚約 4-5 小時 (仍早於 12-19 中午)。

**馬上會踩到的陷阱**：
- 訓練或 rollout 時不要另外開 sim；離線工具前加 `CUDA_VISIBLE_DEVICES=""`，CPU 用 `OMP_NUM_THREADS=4 nice`
- 正在跑的 .sh 不要改；`train_act_match.py` 之後還會被 v2 和對照組讀到，改動要保持相容
- v2 是看到 seed 42 same2 失敗才做的，v2 的 seed 42 同色成績不是盲測，報告要寫明；v1 結果照實保留

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf` 在上一層目錄；評分 §6：Advanced 沒有成功率門檻，看設計、分析、失敗案例、限制、可重現性)。12-19 中午大致做完；報告 12-22 截止，英文 ≤ 15 頁，結構照 §6.3。我們負責 ACT，組員的事和 SmolVLA 不用管
- Entry 已完成：act_v6 + te k 0.01，4 seed 200/200 (experiment_log §12.14)；權重 HF `Eric-Hong/act-toyblocks-entry`
- Advanced 要求：spec §2.2 Requirements 1-6；每個資料集和 checkpoint 要記 commit hash

### 新設定 (color matching) 的設計
- 三種積木依序夾 (bridge → cylinder → triangle)，放進同色箱；箱 14 x 20 x 8 cm 三個並排；訓練 5 色 (紅藍綠黃紫)，新顏色 5 色 (橘青粉紅棕白)；任務文字固定；成功 = 箱內各邊縮 1 cm、低於箱口、60 秒內
- 180 集 = 60 種配色 x 3，箱子位置平衡 (`tasks/toy_blocks_color_matching/matching.py`)
- 和 proposal 不同處 (報告要寫)：沒有 10% 遙控；180 集一次錄完，沒有第二輪；積木區距基座 56-66 cm (proposal 50-65，太近手掌會撞箱緣)；每種形狀在箱內有固定位置
- 測試 (proposal §6)：seen / novel / same2 (2 個同色) / same1 (3 個同色)，各 50 集、seed 42、4 env、te k 0.01；成功率附 Wilson CI，分開報配對正確率和放置完成率。proposal 目標：分布內最佳模型 50%

| 組 | 在測什麼 | 狀態 |
|---|---|---|
| act_cm_match_v1 | 結構化端到端 ACT：BlockMatcher 逐積木選箱 + ACT，從頭訓練，動作 + 配對 loss | 訓練完；seen 50、novel 49 (各 50 集)；same2 / same1 測試中 |
| act_cm_match_v2 | v1 + 40k 步，訓練方法加反事實目標；差別 = ACT 有沒有學會只聽持有積木自己的目標 | 排在 v1 same1 後 |
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、同步數；差別只有配對結構 | 排在 v2 測試後 |

- 三組都用 `random_recolor` (80% 樣本，整張影像同一個色相旋轉)。報告要寫：新顏色 = 示範沒出現過，不是像素上沒看過類似色相；BlockMatcher 有固定視窗的空間先驗

### 流程 (← 現在位置)
1. 環境、腳本示範、驗證 ✔
2. 錄 180 集 ✔
3. 資料檢查 + ontology 驗證 ✔ → v1 訓練 ✔ → 4 種測試 ← 進行中 (same2)
3b. v2 訓練 (同色失敗的改進) → seed 7 小測 → 4 種測試
4. 對照組訓練 → 4 種測試
5. 有餘裕才做：120 集和 180 集比較 (proposal 的資料迭代)；失敗分類 (抓取 / 掉落 / 選錯箱 / 偏差 / 逾時)
6. 報告 (訓練時同步寫)

### 舊設定 (color sorting，6 色、13 cm 箱) 的結果，報告的基本難度 (jsonl 在 `outputs/rollout/fix/`，50 集)
| 模型 | seen s42 | heldout s42 | s123 |
|---|---|---|---|
| act_cs_v1 (端到端) | 12 | 9 | - |
| act_csp_v1 (端到端，成對資料) | 17 | 13 | seen 17 |
| act_csp_aux_v2 (加輔助 loss) | 17 | 12 | - |
| **act_match_ft_v1** (結構化端到端) | **50** | - | seen **50**、heldout **50** |
| Visual-CST v1 (手寫辨色 + ACT) | 46 | 43 | - |
| act_cst_v1 (給真值目標，上限) | 50 | 50 | - |

- 反事實 (60 集)：csp 22、aux2 23、Visual-CST 57 (§12.18、§12.21)
- 發現：動作沒問題，一般 ACT 背場景、比不出顏色；缺的是配對結構，不是影像骨幹 (§12.21-12.22)；舊 matcher 對三角形用排除法，同色會錯 (離線 35%，§12.24)
- 用語：不說 ACT 完全沒學到顏色，不說已證明 causal confusion；match_ft 從真值目標策略微調、有固定區域先驗；seed 42 在舊設定是開發 seed

### 決定 (仍有效)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；push 要先問；commit 不加 co-author
- 報告不處理組員整合；一次只改一個變因

### 工具與指令
- `/c/pai/adv/sim.sh <log名> '<腳本與參數>'` 跑一次 Windows sim；`/c/pai/adv/pull.sh` 同步 Windows clone (要先 commit)；鏈的複本在 `notes/act/raw/advanced/`
- 開發影像重錄：`/c/pai/adv/sim.sh cap_same1 'scripts\advanced\preview_color_sorting.py --task eval/toy_blocks_color_matching_same1_eval.py --num_envs 1 --rounds 60 --settle_steps 25 --seed 7 --enable_cameras --device cuda --npz outputs/cm_dev/same1.npz'`
- 分析：`collect_result.sh`、`paired_stats.py` (McNemar)、`sorting_breakdown.py`、`check_sorting.py --matching`

### 陷阱
- 不要改正在跑的 .sh；不要加 `--headless`；離線工具前加 `CUDA_VISIBLE_DEVICES=""`
- reset 後前 2-18 步畫面有前一集殘影，讀顏色用第 20 步以後
- `color_matcher.py` 的相機和積木位置常數 (`CM_*`) 必須和 env cfg 一致，改一邊要改另一邊
- 用 LeRobotDataset 解碼後再 fork DataLoader，要清 `_default_decoder_cache`
- matcher / checkpoint 在 outputs/ (不進 git)；本機有未 push 的 commit (9bedad3 起)
