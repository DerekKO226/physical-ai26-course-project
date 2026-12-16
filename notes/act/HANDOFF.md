# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 02:00，第 23 次對話進行中)

**方向改變 (使用者 12-17 01:17 決定)**：12-19 中午要大致做完；改用 proposal 的設定重做，能做多少算多少，非必要不做。舊設定 (color sorting) 停在這裡，當作報告的基本難度。細節 experiment_log §12.25。

**舊設定最後結果 (seed 123)**：match_ft seen 50/50、heldout 50/50；csp (一般端到端 ACT) seen 17/50 (McNemar p < 0.001)

**正在跑** (setsid，不要停)：
1. `chain_cm_record.sh` (log `/c/pai/adv/chain_cm_record.log`、錄製 log `gen_cm_v1.log`)：錄 `matching_v1` 180 集，01:51 開始，估 03:45
2. `chain_cm_train.sh` (log `/c/pai/adv/chain_cm_train.log`)：等錄完 → 檢查資料 (要 OK 才繼續) → 訓練主模型 `act_cm_match_v1` 200k (log `outputs/train_act_cm_match_v1.log`) → 4 種測試 (`cm_match_{seen,novel,same2,same1}_s42`) → 對照 `act_cm_plain_v1` 200k → 4 種測試
- 訓練約 7-8 steps/s → 每個模型約 7 小時；每組測試約 45 (多半成功) - 65 分鐘 (多半失敗)

**接下來**：
1. 錄完：跑 ontology 驗證 (`my_specs/color_matching/*.ttl`)；離線測 matcher (`outputs/cm_dev/*.npz`，seed 7)
2. 主模型 4 種測試結果 → 失敗分析 (分選錯箱子 / 抓取 / 掉落 / 逾時)
3. 訓練期間寫報告初稿 (英文，spec §6.3)

**陷阱**：4 env rollout / 錄製不能和訓練同時跑；評估 seed 42 不拿來調整模型，開發用 seed 7；本機有未 push 的 commit (9bedad3 起)，push 要先問

## 計畫全貌 (以下是舊設定 color sorting 的紀錄；新設定見上面「最新」和 §12.25)

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf`，評分 §6：Advanced 沒有成功率門檻，看設計、分析、失敗案例、限制、可重現性；Entry 報告 + 海報 100%，Advanced 最多 +20%)；報告 12-22 截止，英文 ≤ 15 頁，結構照 spec §6.3。我們負責 ACT，組員的事不用管
- Entry：act_v6 + te k 0.01，修正後 4 seed 200/200 (§12.14)；權重 HF `Eric-Hong/act-toyblocks-entry`
- Advanced (spec §2.2 Requirements 1-6)：自訂任務、自製環境、改 pipeline、ontology 驗證；5 完整程式 + 安裝說明 + 評估流程，6 可重現性檢查表；每個資料集和 checkpoint 記 commit hash (spec 第 469 行)

### Advanced 題目
- bridge / cylinder / triangle 依序夾，6 色每集抽 3 色；3 箱位置固定、顏色另排；放進同色箱。heldout = 4 組保留的三色組合 (熟悉顏色的新組合，不叫 unseen color)
- 我們是 proposal 的基本難度 (使用者 12-14)；proposal §6 的新顏色、2 個積木同色測試已加做 (使用者 12-16 19:00)；3 個同色不做，寫成限制

### 每一組在測什麼 (修正後評估，seed 42，te k 0.01；jsonl 在 `outputs/rollout/fix/`)
| 模型 | 方法 | seen | heldout | cf (60 集 / 20 場景) |
|---|---|---|---|---|
| act_cs_v1 | 端到端，sorting_v1 300 場景 | 12/50 | 9/50 | - |
| act_csp_v1 | 端到端，sorting_paired_v1 (100 場景 × 3 拉丁方陣) | 17/50 | 13/50 | 22/60，2/20 |
| act_csp_aux_v2 | csp + aux loss | 17/50 | 12/50 | 23/60，2/20 |
| act_csp_cperm_v1 | csp + 顏色排列增強 (端到端) | s123 (訓練待接續) | s123 | s123 |
| **act_match_ft_v1** | 結構化端到端：配對模組在迴圈內，動作 + 配對 loss，從 act_cst_v1 微調 40k，sorting_v1 | **50/50** (s123 也是 50/50) | **50/50** (s123) | s123 |
| act_match_a0_v1 | 同上但隨機 matcher、只用動作 loss (訓練 match_acc 1.000) | s123 | s123 | - |
| matcher_v1 + act_cst | 學習式模組化 (hard 目標) | 不跑了 (s42 取消) | - | - |
| act_cst_v1 | state 加 9 維真值目標 (上限) | 50/50 | 50/50 | - |
| Visual-CST v1 / v2 | 手寫辨色 + cst (模組化) | 46/50 / s123 | 43/50 / s123 | 57/60，17/20 / - |

### 主要發現
- 動作沒問題：cst 100%；Visual-CST v1 辨色全對的 146/146 集成功，失敗 = 渲染殘影造成的讀錯 (§12.22)
- 端到端 ACT 背場景：aux head 訓練 100%、新佈局 bridge 33%；公平 probe csp / aux2 bridge 約 44% (§12.21)
- 逐物件 probe (`outputs/latent/objprobe/`，§12.22)：凍結 ResNet18 layer4 + 共用比較頭新佈局 bridge 95%，layer3 100%，ROI 平均 RGB 90%；所以缺的是配對結構，不是 tower。codex 另指出 paired 還有「認場景 + 看一個箱子絕對顏色」捷徑 (`raw/advanced/codex_review_1216b.md`)
- 報告用語：不說 ACT 完全沒學到顏色；不說已證明 causal confusion；cf 以 20 場景為單位；act_match 要註明從真值目標策略微調、固定區域先驗

### 流程 (← 現在位置)
1-12. 任務、資料、cs / csp / cst / aux2、Visual-CST v1、cf、公平 probe ✔
13. 逐物件 probe、配對模組、殘影診斷、Visual-CST v2、dinov2、tower P3 ✔
14. act_match ft / a0 訓練 ✔；cperm 訓練 160k (chain_next 會接續)
15. match_ft s42 seen 50/50 ✔ (其餘 s42 取消，改 s123)
16. seed 123 主要評估 ← 進行中 (chain_s123_main)，再 proposal 測試 + cperm + 其餘 (chain_next)；12-17 結束停止加實驗
17. 12-18 起寫報告

### 評估設計
- seen `eval/toy_blocks_color_sorting_eval.py`、heldout `..._heldout_eval.py`、反事實 `..._counterfactual_eval.py`；4 env、50 集 (cf 60)；初始條件只由 seed + 集數決定，可逐集配對 (McNemar)；成功率附 Wilson CI；bridge 是最乾淨的辨色指標
- 工具在 `notes/act/raw/advanced/`：sorting_breakdown / compare_factors / paired_stats / counterfactual_breakdown / feature_probe / tower_probe / object_probe / vdiag_breakdown

### 決定 (仍有效)
- 一次只改一個變因；300k、每 20k 存 (act_match 微調 40k)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；push 要先問；commit 不加 co-author；組上 main 由組員維護
- 使用者 12-16：要端到端架構；不用贏過 Visual-CST；不重錄示範資料

### 陷阱
- 鏈的等待條件只用 `pgrep`；鏈原始檔在 `notes/act/raw/advanced/`，執行的是 `/c/pai/adv/` 的複本；不要改正在跑的 .sh
- 離線工具前加 `CUDA_VISIBLE_DEVICES=""`；Windows 上 sim 不加 `--headless`
- LeRobot 預設影像增強含 hue / saturation，會破壞顏色線索 (我們關掉)
- reset 後前 2-18 步畫面有前一集顏色殘影：讀目標一律用第 20 步以後
- 測試 `.venv/bin/python -m pytest -q tests` 約 2 分鐘；experiment_log 用中文寫
