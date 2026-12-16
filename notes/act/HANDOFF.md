# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-16 13:55，第 21 次對話；使用者 13:50 回來，離開模式結束，要他決定的事照常問)

**這次做了什麼** (細節 experiment_log §12.23)：matcher_v1 定版 (epoch 39，沒看過的資料 100%)；vdiag 50 集 46/50，第 18 步起 50/50 讀對，失敗全是 v1 前 10 步投票讀到殘影，v2 窗口 (20-39) 有根據；DINOv2 逐物件 probe 不比 ResNet18 好；tower P3 (整張影像 + attn 頭) DINOv2 > ResNet18，但兩者都遠低於逐物件結構。matchcheck 3/3。act_match_ft 訓練連掛 3 次 = build_bank 在主程序留下 LeRobot decoder 快取，fork 的 worker 共用檔案位置；修正 commit 9bedad3 (只影響 WSL 訓練，Windows 不用 pull)，chain_match 停掉改跑 chain_match2。

**正在跑** (setsid，不要停；判完成只用 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'`)：
1. cperm 訓練程序 (pid 3238125，原 chain_cperm 啟動的，chain_cperm 的 bash 已停)：act_csp_cperm_v1 300k (log `outputs/train_act_csp_cperm_v1.log`，13:50 在 174k，7.9 step/s，估 18:20 完)
2. `chain_s42` (log `/c/pai/adv/chain_s42.log`，13:52 起，取代 chain_cperm / chain_match2 的等待部分)：等訓練 pid 結束 (沒到 300k 就接續) → cperm 到 Windows → **match_ft s42 seen (估 19:25 出結果，使用者最想知道)** → cperm seen / heldout / cf → match_ft heldout / cf → matcherv1_cst seen / heldout → vcstfix seen / heldout / cf → match_a0 seen / heldout，印 `chain_s42 finished` (估 12-17 08:30)
3. `chain_s123` (log `/c/pai/adv/chain_s123.log`)：等 chain_s42 → seed 123 4 env：match_ft / csp / cperm / vcstfix / cst 的 seen + heldout，再 cf match_ft / csp / cperm (估 12-17 22:00 完)
4. act_match_ft_v1、act_match_a0_v1 40k 已訓練完 (l1 0.0221 / 0.0222，match_acc 都 1.000)，ft 的 sim sanity (seed 7，1 env) 3/3

**接下來**：
1. match_ft s42 seen 結果 (約 19:25) 馬上報告使用者：vs act_cs_v1 12/50 (同資料 sorting_v1)、csp 17/50、Visual-CST v1 46/50、cst 50/50；`paired_stats.py` McNemar
2. (siglip 已補進 §12.23)
3. s42 結果出來：act_match vs act_cs_v1 (同資料 sorting_v1)、vs csp / cperm (`paired_stats.py`，cf 以場景)；vcstfix vs Visual-CST v1 (46/50)；結果寫 §12.23 並更新「每一組在測什麼」表
4. seed 123 結果出來後算主要結果 (Wilson CI + McNemar)；12-18 起寫報告

**要使用者決定的事**：無 (push 要先問；本機有未 push 的 commit 9bedad3 等)。

**馬上會踩到的陷阱**：
- seed 42 是辨色器 / 讀取窗口的開發資料，主要結果用 seed 123
- 等待迴圈不要用 `pgrep -f` 比對會出現在自己命令列裡的字串 (會比對到自己，永遠等不完)；改用 `kill -0 <pid>` 或 log 關鍵字
- 自訂訓練腳本若在 fork DataLoader 前用 LeRobotDataset 解碼影片，要清 `lerobot.datasets.video_utils._default_decoder_cache`
- matcher .pt 在 outputs/ (不進 git)，要另外複製到 Windows clone；改 rollout.py 後要 Windows pull
- 4 env rollout 不能和訓練同時跑 (VRAM)；1 env 可以但 sim 啟動時可能讓訓練 CUDA unknown error (12-16 11:49)；不同 `--num_envs` 初始條件不同，不能配對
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
13. 逐物件 probe、配對模組、殘影診斷、Visual-CST v2、dinov2、tower P3 ✔
14. cperm 訓練 + act_match 訓練 ← 進行中 (cperm 05:38 起，act_match 06:29 起)
15. s42 評估 (cperm、act_match、matcher+cst、vcstfix) ← 排隊 (chain_cperm / chain_match2)
16. seed 123 主要評估 ← 已排 (chain_s123)；12-17 結束停止加實驗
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
