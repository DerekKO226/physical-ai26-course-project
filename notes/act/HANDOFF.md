# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-16 05:05，第 20 次對話結束；使用者 04:45 起睡覺，授權自動做下去)

**這次做了什麼** (細節 experiment_log §12.21-§12.22)：cf_aux2 23/60、三集全成功 2/20 場景 (= csp)；公平 probe：aux2 encoder 不比 csp 好。逐物件 probe：凍結 ResNet18 layer4 + 共用比較頭，新佈局 bridge 95%，只用 ROI 平均 RGB 也有 90%，所以**瓶頸是 ACT 缺配對結構**，不是 tower 或資料量。學習式配對模組 `scripts/advanced/color_matcher.py` 在沒看過的資料上 100%，沒訓練也有 70-80%。Visual-CST 失敗根因 = reset 後的渲染殘影 (前 2-18 步混入前一集顏色)，v2 改成第 20-39 步排列投票 + 箱色重複棄權 (commit 5ff9019，Windows 已 pull)。結構化端到端 ACT 訓練腳本 `scripts/advanced/train_act_match.py`。

**正在跑** (setsid，不要停；判完成只用 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'`)：
1. vdiag_seen_s42：chain_vdiag 主腳本已停，只剩子程序跑完 seen，約 05:45 結束，heldout 不跑。jsonl 看 `/c/pai/adv/vdiag_seen_s42.log` 的 `per-episode log:`
2. `chain_cperm`：vdiag 後訓練 act_csp_cperm_v1 300k (log `outputs/train_act_csp_cperm_v1.log`，和 act_match 共用 GPU 時會變慢，約 17:00-20:00) → s42 seen / heldout / cf
3. `chain_match` (log `/c/pai/adv/chain_match.log`)：cperm 訓練開始後 → `matchcheck_cst_seen_s42` (1 env 3 集，驗證 `--matcher_target`) → 訓練 act_match_ft_v1、act_match_a0_v1 (各 40k，log `outputs/train_act_match_*.log`) → 等 chain_cperm 結束 → s42：match_ft seen/heldout/cf、matcherv1_cst seen/heldout、vcstfix seen/heldout/cf、match_a0 seen/heldout，最後印 `chain_match finished`
4. CPU：matcher_v1 重訓 (`outputs/matcher/fit_matcher_v1.log`，約 05:20 結束)；objprobe dinov2 (`outputs/latent/objprobe/objprobe.log`，印 `objprobe finished`)；tower_probe (`outputs/latent/tower_probe.log` 印 `tower_probe finished`；resnet18 重跑在 `outputs/latent/tower_fit_resnet18.log`)

**接下來**：
1. **05:45 前確認 `outputs/matcher/matcher_v1.pt` 存在** (chain_match 會複製它)；重訓失敗就 `cp outputs/matcher/matcher_v1_epoch0.pt outputs/matcher/matcher_v1.pt`
2. matchcheck 結果 (chain_match.log)：有 Traceback 就修 rollout.py → commit → Windows pull (runbook) → 停 chain_match 重排
3. vdiag 50 集跑完：`vdiag_breakdown.py` 確認第 20 步後都讀對，補 §12.22；dinov2 objprobe、tower P3 結果寫 log
4. act_match 訓練 log 看 `match:` 行 (match_acc、l1)；s42 結果出來比較 act_match vs act_cs_v1 (同資料 sorting_v1)、vs csp / cperm (`paired_stats.py`，cf 以場景)
5. 排 seed 123 主要評估鏈 (act_match、cperm、csp、cst、vcstfix 的 seen / heldout，重要的加 cf)，接在 chain_match 後，12-17 結束前跑完；12-18 起寫報告

**要使用者決定的事**：無 (push 要先問)。

**馬上會踩到的陷阱**：
- seed 42 是辨色器 / 讀取窗口的開發資料，主要結果用 seed 123
- matcher .pt 在 outputs/ (不進 git)，要另外複製到 Windows clone；改 rollout.py 後要 Windows pull
- 4 env rollout 不能和訓練同時跑 (VRAM)；1 env 可以
- act_match 從 act_cst_v1 (真值目標訓練) 微調，固定區域是人給的空間先驗，報告要寫清楚

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf`，評分 §6：Advanced 沒有成功率門檻，看設計、分析、失敗案例、限制、可重現性；Entry 報告 + 海報 100%，Advanced 最多 +20%)；報告 12-22 截止，英文 ≤ 15 頁，結構照 spec §6.3。我們負責 ACT，組員的事不用管
- Entry：act_v6 + te k 0.01，修正後 4 seed 200/200 (§12.14)；權重 HF `Eric-Hong/act-toyblocks-entry`
- Advanced (spec §2.2 Requirements 1-6)：自訂任務、自製環境、改 pipeline、ontology 驗證；5 完整程式 + 安裝說明 + 評估流程，6 可重現性檢查表；每個資料集和 checkpoint 記 commit hash (spec 第 469 行)

### Advanced 題目
- bridge / cylinder / triangle 依序夾，6 色每集抽 3 色；3 箱位置固定、顏色另排；放進同色箱。heldout = 4 組保留的三色組合 (熟悉顏色的新組合，不叫 unseen color)
- 我們是 proposal 的基本難度 (使用者 12-14)；proposal §6 的分布外顏色、同色測試先不做 (使用者 12-16)，報告寫成限制 / future work

### 每一組在測什麼 (修正後評估，seed 42，te k 0.01；jsonl 在 `outputs/rollout/fix/`)
| 模型 | 方法 | seen | heldout | cf (60 集 / 20 場景) |
|---|---|---|---|---|
| act_cs_v1 | 端到端，sorting_v1 300 場景 | 12/50 | 9/50 | - |
| act_csp_v1 | 端到端，sorting_paired_v1 (100 場景 × 3 拉丁方陣) | 17/50 | 13/50 | 22/60，2/20 |
| act_csp_aux_v2 | csp + aux loss | 17/50 | 12/50 | 23/60，2/20 |
| act_csp_cperm_v1 | csp + 顏色排列增強 (端到端) | chain_cperm | | |
| **act_match_ft_v1** | 結構化端到端：配對模組在迴圈內，動作 + 配對 loss，從 act_cst_v1 微調 40k，sorting_v1 | chain_match | | |
| act_match_a0_v1 | 同上但隨機 matcher、只用動作 loss | chain_match | | - |
| matcher_v1 + act_cst | 學習式模組化 (hard 目標) | chain_match | | - |
| act_cst_v1 | state 加 9 維真值目標 (上限) | 50/50 | 50/50 | - |
| Visual-CST v1 / v2 | 手寫辨色 + cst (模組化) | 46/50 / chain_match | 43/50 / chain_match | 57/60，17/20 / chain_match |

### 主要發現
- 動作沒問題：cst 100%；Visual-CST v1 辨色全對的 146/146 集成功，失敗 = 渲染殘影造成的讀錯 (§12.22)
- 端到端 ACT 背場景：aux head 訓練 100%、新佈局 bridge 33%；公平 probe csp / aux2 bridge 約 44% (§12.21)
- 逐物件 probe (`outputs/latent/objprobe/`，§12.22)：凍結 ResNet18 layer4 + 共用比較頭新佈局 bridge 95%，layer3 100%，ROI 平均 RGB 90%；所以缺的是配對結構，不是 tower。codex 另指出 paired 還有「認場景 + 看一個箱子絕對顏色」捷徑 (`raw/advanced/codex_review_1216b.md`)
- 報告用語：不說 ACT 完全沒學到顏色；不說已證明 causal confusion；cf 以 20 場景為單位；act_match 要註明從真值目標策略微調、固定區域先驗

### 流程 (← 現在位置)
1-12. 任務、資料、cs / csp / cst / aux2、Visual-CST v1、cf、公平 probe ✔
13. 逐物件 probe、配對模組、殘影診斷、Visual-CST v2 ✔；dinov2 / tower P3 ← CPU 進行中
14. cperm 訓練 + act_match 訓練 ← 進行中 (05:45 起)
15. s42 評估 (cperm、act_match、matcher+cst、vcstfix) ← 排隊
16. seed 123 主要評估 ← 待排；12-17 結束停止加實驗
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
