# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 01:56，第 23 次對話結束)

**方向改變 (使用者 12-17 同意)**：改用 proposal (`docs/Group4_advanced_proposal.pdf`) 的設定重做，**12-19 中午大致做完**，非必要的不做、盡量加速。舊設定 (color sorting) 停止加實驗，當作報告的基本難度。細節 experiment_log §12.25。

**這次做的**：
- 舊設定最後一組 csp seen s123 = 17/50 (match_ft 同場景 50/50，p < 0.001)；其餘舊實驗取消，舊鏈已停
- 新任務 `HCIS-ToyBlocksColorMatching-SingleArm-v0`：環境、資產、顏色排程、腳本示範、4 個評估檔都完成；腳本示範 16/16，3 個同色放一箱 4/4 (後者在積木外移 3 cm 之前測的)
- 新配對模組 `BlockMatcher` (每個積木各自選箱)、隨機變色增強、從頭訓練和一般 ACT 模式；只做過 CPU 3 步試跑，**還沒真的訓練過，也沒在 rollout 用過**
- 資料驗證軸加 `cp:minEpisodesPerAssignment`，spec 在 `my_specs/color_matching/`；pytest 相關測試過，整套還沒跑

**正在跑** (setsid，不要停；pid 用 `pgrep -af '^/bin/bash /c/pai/adv/chain_cm'` 看)：
1. `chain_cm_record.sh`：01:51 開始錄 `matching_v1` 180 集 = 45 輪。完成 = `/c/pai/adv/chain_cm_record.log` 出現 `recording finished`。進度：`grep -ac 'Round done' /c/pai/adv/gen_cm_v1.log`。01:54 第 1 輪 4/4，正在存檔；存檔比預期慢，每輪可能 2.5-4.5 分鐘，估 04:00-05:15 錄完 (先前跟使用者說 04:00，要用實測更新)
2. `chain_cm_train.sh` (log `/c/pai/adv/chain_cm_train.log`，完成 = `chain_cm_train finished`)：等錄完 → 檢查資料 (`outputs/check_matching_v1.log` 最後一行 OK 才繼續) → 訓練 `act_cm_match_v1` 200k (約 7 小時，log `outputs/train_act_cm_match_v1.log`) → 4 種測試 `cm_match_{seen,novel,same2,same1}_s42` (log `/c/pai/adv/<名>.log`，每組約 45-65 分鐘) → 對照 `act_cm_plain_v1` 200k → 4 種測試。整條估 12-18 清晨跑完

**接下來**：
1. 量錄製實際速度，更新時程；抽看前幾集畫面
2. 從 Windows 重新複製開發影像：`cp /c/pai/physical-ai26-course-project/outputs/cm_dev/*.npz outputs/cm_dev/`。**WSL 現有的 01:44 版是舊積木位置，不能用**；same1 還在錄 (`cap_same1.log` 出現 `wrote` 才算好)，沒錄完就重跑 (指令見全貌)
3. 錄完：確認檢查是 OK、主模型開始訓練、log 裡 `match_acc` 上升；跑 ontology 驗證 (`store.py ingest` / `verify`，指令見 runbook)
4. 訓練早期 (20k 存檔) 用 CPU 拿開發影像測 matcher 在 4 種情況的準確率；新顏色或同色不準就早點改、重訓
5. 訓練期間寫報告初稿 (英文，spec §6.3)

**要使用者決定的**：目前沒有。push 要先問。

**馬上會踩到的陷阱**：
- 資料檢查不過時鏈會停 (最可能是手臂靜止 > 30 幀或某種配色 < 2 集)。先判斷是不是真問題，修好後重跑 `setsid nohup /bin/bash /c/pai/adv/chain_cm_train.sh > /c/pai/adv/chain_cm_train.log 2>&1 < /dev/null &`
- 訓練時不要開 sim，4 env 的錄製 / rollout 也不能和訓練同時跑
- 評估 seed 42 在新設定是測試資料，不拿來調模型；開發用 seed 7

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
| act_cm_match_v1 | 結構化端到端 ACT：BlockMatcher 逐積木選箱 + ACT，從頭訓練，動作 + 配對 loss | 等資料 |
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、同步數；差別只有配對結構 | 排在主模型後 |

- 兩組都用 `random_recolor` (80% 樣本，整張影像同一個色相旋轉)。報告要寫：新顏色 = 示範沒出現過，不是像素上沒看過類似色相；BlockMatcher 有固定視窗的空間先驗

### 流程 (← 現在位置)
1. 環境、腳本示範、驗證 ✔
2. 錄 180 集 ← 進行中
3. 資料檢查 + ontology 驗證 → 主模型訓練 → 4 種測試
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
