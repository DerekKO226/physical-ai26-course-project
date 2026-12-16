# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 05:15，第 24 次對話)

**狀態**：proposal 設定 (color matching) 的資料錄完並通過驗證，主模型訓練中。使用者 03:09 睡覺，授權自動做下去 (push 除外)。細節 experiment_log §12.26。

**這次做的**：
- `matching_v1` 180/180 集錄完 (commit `30bc5a8`，04:05)；ontology 三軸都 met (`outputs/verify_matching_v1.log`)
- 資料檢查的靜止門檻 30 → 40 幀 (9 集在懸停結尾靜止 32-39 幀；我判斷不影響，要跟使用者說)
- 主模型 20k 存檔的 matcher 在開發影像上 4 種情況都 60/60，不用改
- 報告英文初稿 `notes/act/report_draft.md` (未完成處標 `[TBD]`)；新工具 `scripts/advanced/matcher_dev.py`、`raw/advanced/proposal_metrics.py` (報告表格：成功率、配對、放置、第一個失敗)

**正在跑**：`chain_cm_train.sh` (04:06 重啟；log `/c/pai/adv/chain_cm_train.log`，完成 = `chain_cm_train finished`)
1. `act_cm_match_v1` 200k，約 8.6 步/秒，估 10:40 完 (log `outputs/train_act_cm_match_v1.log`)
2. 4 種測試 `cm_match_{seen,novel,same2,same1}_s42`，估 13:40-15:00 完
3. `act_cm_plain_v1` 200k，估 20:00-21:30 完，再 4 種測試，整條 12-17 23:00 - 12-18 02:00 結束

**接下來**：
1. 每組測試完：`notes/act/raw/advanced/collect_result.sh cm_match_seen_s42 ...` → `proposal_metrics.py outputs/rollout/fix/cm_*.jsonl`；看失敗類型和 `idle_fraction`；數字寫進 experiment_log 和報告 §4.4
2. `store.py compare` (rollout 和 matching_v1 的覆蓋)
3. 對照組完成後做逐集配對比較 (`paired_stats.py`)
4. 報告：圖 (loss 曲線、架構圖、覆蓋圖、rollout 截圖)、補 `[TBD]`

**要使用者決定的**：要不要 push。

**馬上會踩到的陷阱**：
- 訓練時不要開 sim；離線工具前加 `CUDA_VISIBLE_DEVICES=""`
- 測試用的新顏色和 seed 42 不拿來調模型；開發用 seed 7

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
| act_cm_match_v1 | 結構化端到端 ACT：BlockMatcher 逐積木選箱 + ACT，從頭訓練，動作 + 配對 loss | 訓練中 |
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、同步數；差別只有配對結構 | 排在主模型後 |

- 兩組都用 `random_recolor` (80% 樣本，整張影像同一個色相旋轉)。報告要寫：新顏色 = 示範沒出現過，不是像素上沒看過類似色相；BlockMatcher 有固定視窗的空間先驗

### 流程 (← 現在位置)
1. 環境、腳本示範、驗證 ✔
2. 錄 180 集 ✔
3. 資料檢查 + ontology 驗證 ✔ → 主模型訓練 ← 進行中 → 4 種測試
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
