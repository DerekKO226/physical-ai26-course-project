# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-16 04:00，第 19 次對話結束)

**這次做了什麼** (細節 experiment_log §12.18-§12.20)：aux2 rollout 沒改善 (seen 17、heldout 12，vs csp McNemar p 1.0)，aux head 在沒看過的資料 bridge 33-49% (背資料)。Visual-CST seen 46/50、heldout 43/50、cf 57/60，失敗集 = 辨色錯的集。codex 兩次審查 (herdr)。使用者同意：修辨色器、**顏色排列增強訓練** (`act_csp_cperm_v1`)、seed 123 當主要結果、12-18 起寫報告。

**正在跑** (setsid，不要停；判完成只用 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'`)：
1. `chain_rest`：cf_aux2_300k_s42 (02:15 起，約 04:45 結束，印 `chain_rest finished`)
2. `chain_vdiag`：等 chain_rest → vdiag_seen_s42、vdiag_heldout_s42 (重現辨色失敗，逐步紀錄 + 前 12 步影像在 Windows `outputs/rollout/vdiag/`)，約 06:45 結束
3. `chain_cperm`：等 chain_vdiag → 訓練 act_csp_cperm_v1 300k (log `outputs/train_act_csp_cperm_v1.log`，約 17:00) → rollout cperm_300k_seen/heldout_s42、cf_cperm_300k_s42 (約 20:00)，印 `chain_cperm finished`
4. CPU：公平 probe `outputs/latent/fairprobe_{act_csp_v1,act_csp_aux_v2}.log` (約 04:30)；tower 比較 `outputs/latent/tower_probe.log` (`raw/advanced/tower_run.sh`，印 `tower_probe finished`，約 06:00)

**接下來**：
1. cf_aux2：jsonl 複製到 `outputs/rollout/fix/cf_aux2_300k_s42.jsonl` (路徑看 `/c/pai/adv/cf_aux2_300k_s42.log` 的 `per-episode log:`)，`counterfactual_breakdown.py`；以場景報 (csp 2/20、vcst 17/20 三集全成功)
2. 公平 probe、tower 結果寫 §12.19 / §12.20 (主看 bridge、attention 頭；codex：linear 頭對此題先天不利、early stopping 沒依場景切分)
3. vdiag 完成後：看 progress `visual_steps` 和影像找 8:2 分票、箱色讀成重複的原因 → 修 `visual_sorting_target.py` / `rollout.py VisualSortingTarget`：對 6 種合法排列投票、箱色重複時棄權、必要時跳過出錯的步 → 測試、commit、Windows pull → 新鏈接在 chain_cperm 後：vcstfix s42 seen/heldout/cf；**seed 123**：vcstfix、csp、cperm (seen/heldout/cf)、cst (seen/heldout)
4. cperm 結果：和 csp 逐集配對 (`paired_stats.py`、cf 以場景)，寫 §12.21
5. 可選 (CPU)：學習式 matching + CST (codex 方法二)
6. 12-17 結束停止加實驗；12-18 起寫報告 (英文 ≤ 15 頁，對上 spec Requirements 1-6)

**要使用者決定的事**：無。

**馬上會踩到的陷阱**：
- seed 42 已是辨色器的開發資料，主要結果用 seed 123
- 修 rollout.py 後要 Windows pull (runbook)；sim 在跑時 pull 不影響正在跑的 Python
- CPU 工作互搶 (probe 兩個 + tower 同時跑很慢)；sim 用 `--step_hz 0`，結果不受 CPU 影響
- 使用者的遊戲 (約 7 GB GPU) 開著時鏈卡在 `gpu_wait`

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止。我們負責 ACT；組員的事不用管，把我們的系統做到最好 (使用者 12-16)
- Entry：act_v6 + te k 0.01，修正後 4 seed 200/200 (§12.14)；權重在 HF `Eric-Hong/act-toyblocks-entry`
- Advanced (spec §2.2 Requirements 1-6)：自訂任務 + 成功 / 評估條件、自製環境、改 pipeline、擴充 ontology 驗證；**5 完整程式 + 安裝說明 + 評估流程 (seed、資料切分)、6 可重現性檢查表**；spec 第 469 行：報告的每個資料集和 checkpoint 要記 commit hash

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle 依序夾，6 色每集抽 3 色；3 箱位置固定、顏色另排；放進同色箱。4 組三色保留 (`sorting.HELDOUT_COLOR_SETS`)：heldout = 熟悉顏色的新組合，不叫 unseen color
- 我們是 proposal 的基本難度 (使用者 12-14)

### 每一組在測什麼 (修正後評估，seed 42，te k 0.01)
| 模型 | 方法 | seen | heldout | cf (60 集 / 20 場景) |
|---|---|---|---|---|
| act_cs_v1 | sorting_v1 300 集 | 12/50 | 9/50 | - |
| act_csp_v1 | sorting_paired_v1 (100 場景 × 3 拉丁方陣) | 17/50 | 13/50 | 22/60，三集全成功場景 2/20 |
| act_csp_aux_v2 | csp + aux loss (z=0、分岔前) + 關鍵幀 ×3 | 17/50 | 12/50 | chain_rest |
| **act_csp_cperm_v1** | csp + 顏色排列增強 (`scripts/advanced/train_act_cperm.py`) | chain_cperm | | |
| act_cst_v1 | state 加 9 維真值目標 (上限) | 50/50 | 50/50 | - |
| Visual-CST | cst + 前視角手寫辨色 (模組化，報告分開列) | 46/50 | 43/50 | 57/60，17/20 |
jsonl 都在 `outputs/rollout/fix/`。

### 主要發現 (§12.15-§12.20)
- 動作沒問題：cst 100%；Visual-CST 辨色全對的 146/146 集成功
- 端到端瓶頸是顏色配對的泛化：aux head 訓練 100%，sorting_val bridge 33% / sorting_v1 49% (`outputs/latent/aux_head_eval_aux2_300k.log`)。codex：paired 仍有捷徑「認場景 + 看一個箱子的絕對顏色」，顏色排列增強直接打掉它
- Visual-CST 失敗 14 次：10 次兩積木同箱 (fallback bug + 各積木獨立投票)、多為 8:2 分票；錄製資料前幾幀辨色正常 (§12.19)，要在 sim 裡查 (vdiag)
- 報告用語 (codex)：不說 ACT 完全沒學到顏色；不說已證明 causal confusion；cf 以 20 場景為單位

### 流程 (← 現在位置)
1-11. 任務、資料、cs / csp / cst、修正後重評 ✔
12. aux2、Visual-CST、cf_csp / cf_vcst ✔；cf_aux2 ← 進行中
13. 診斷：公平 probe、tower 比較 (CPU) ← 進行中；vdiag ← 排隊
14. cperm 訓練 + s42 評估 ← 排隊 (06:45-20:00)
15. 修辨色器 → vcstfix s42；seed 123 主要評估 (vcstfix、csp、cperm、cst)
16. 12-18 起寫報告。不做：再訓練端到端 (合併資料)、資料量實驗、proposal 的新顏色測試、csp 600k

### 評估設計
- seen `eval/toy_blocks_color_sorting_eval.py`、heldout `..._heldout_eval.py`、反事實 `..._counterfactual_eval.py` (每 3 集同場景只輪換箱色)
- 4 env、50 集 (cf 60)；初始條件只由 seed + 集數決定，可逐集配對 (McNemar)；指標：成功率 (Wilson CI)、每積木放對、分答案箱子看、permutation test (打亂答案) 當基準；bridge 是最乾淨的辨色指標 (cylinder 基準 50%、triangle 不需辨色)
- 工具在 `notes/act/raw/advanced/`：sorting_breakdown / compare_factors / paired_stats / counterfactual_breakdown / aux_head_eval / feature_probe / tower_probe

### 決定 (仍有效)
- 一次只改一個變因；每步對照 entry 經驗 (§9-11)；300k、每 20k 存
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；不再提供資訊的實驗可以停 (先問)
- push 要先問 (12-15：本地更新不用推)；commit 不加 co-author；組上 main 由組員維護
- 4 env rollout 不能和訓練同時跑

### 陷阱
- 鏈的等待條件只用 `pgrep` (不要 grep `all done`，§12.17)；鏈原始檔在 `notes/act/raw/advanced/`，執行的是 `/c/pai/adv/` 的複本
- 離線工具前加 `CUDA_VISIBLE_DEVICES=""`；Windows 上 sim 不加 `--headless`
- LeRobot 預設影像增強含 hue / saturation，會破壞顏色線索 (我們關掉；cperm 是自己的一致換色)
- 顏色增強門檻：紅 / 黃靠近木頭色相，要嚴格飽和度門檻 (§12.20)
- 測試 `.venv/bin/python -m pytest -q tests` 約 2 分鐘 (加 timeout 或背景)
- experiment_log 用中文寫
