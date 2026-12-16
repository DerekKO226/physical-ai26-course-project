# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-16 18:25，第 21 次對話結束；使用者在，開新對話繼續等結果)

**這次做了什麼** (細節 experiment_log §12.23)：
- matcher_v1 定版 (epoch 39，沒看過的資料 100%)
- vdiag 50 集 46/50：第 18 步起 50/50 讀對，失敗全是 v1 前 10 步投票讀到殘影，v2 窗口 (20-39) 有根據
- tower 比較：DINOv2 / SigLIP 逐物件或整張影像都遠低於逐物件結構 (90-100%)，換 tower 不是解法
- act_match_ft_v1 (matcher_v1 起始，動作 + 配對 loss) 與 act_match_a0_v1 (隨機 matcher，只用動作 loss) 40k 都訓練完，l1 0.0221 / 0.0222，match_acc 都 1.000；a0 第 8k 步起 match_acc ≥ 0.999 = 結構讓端到端 ACT 只靠動作訊號就學會配對 (報告重點)。都已在 Windows `outputs/train/act_match_{ft,a0}_v1_40k_te` (te 0.01)
- 修 bug：train_act_match 在 fork 前解碼影片留下 LeRobot decoder 快取 → worker 共用檔案位置，commit 9bedad3
- 14:00-18:13 使用者要用電腦全部暫停；cperm 訓練停在 176.7k，`checkpoints/last` = 160k

**正在跑** (setsid，不要停；判完成只用 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'`)：
1. `chain_s42` (log `/c/pai/adv/chain_s42.log`，18:14 起)：**match_ft_40k_seen_s42 (18:16 開始，log `/c/pai/adv/match_ft_40k_seen_s42.log`，第一輪 4/4，估 19:20 完)** → 從 160k 接續 cperm 訓練到 300k (約 4.5 小時，log `outputs/train_act_csp_cperm_v1.log`) → cperm 到 Windows → cperm seen / heldout / cf → match_ft heldout / cf → matcherv1_cst seen / heldout → vcstfix seen / heldout / cf → match_a0 seen / heldout，印 `chain_s42 finished` (估 12-17 13:00)
2. `chain_s123` (log `/c/pai/adv/chain_s123.log`)：等 chain_s42 → seed 123 4 env：match_ft / csp / cperm / vcstfix / cst 的 seen + heldout，再 cf match_ft / csp / cperm (估 12-18 02:30，超過 12-17)

**接下來**：
1. match_ft s42 seen 結果出來**馬上報告使用者** (他最想知道新的 E2E ACT 有沒有改善)：比 act_cs_v1 12/50 (同資料 sorting_v1，主要對照)、csp 17/50、Visual-CST v1 46/50、cst 50/50；Wilson CI；McNemar (`raw/advanced/paired_stats.py`，jsonl 複製到 `outputs/rollout/fix/`)；`sorting_breakdown.py` 看每個積木。寫 §12.23、更新「每一組在測什麼」表
2. 同時給使用者排程建議並讓他決定 (見下)
3. s42 其餘結果、seed 123 主要結果 (Wilson CI + McNemar)；12-18 起寫報告

**要使用者決定的事** (match_ft seen 結果出來後問；18:20 已跟他討論過)：
- 問題：剩下的訓練只有 cperm (純端到端 csp + 顏色排列增強，無配對結構的對照組，回答「改善是結構還是增強」；act_match 的開頭影像也有顏色排列版本，所以有對照價值)。cperm 訓練 4.5 小時 + 3 rollout 約 3 小時，是 s123 拖到 12-18 的原因
- 我的建議：match_ft 明顯改善 → 先跑 s123 主要結果 (match_ft、csp、vcstfix 的 seen / heldout)，cperm 有時間再補；沒改善 → cperm 更重要，照現在順序。不推薦用 cperm 160k 直接評估 (步數和其他 300k 不同，csp probe 200k→300k 還在進步)
- 換順序的做法：在 cperm 訓練開始前或訓練中停掉 chain_s42 (訓練中就停 bash + 訓練程序，從最近的 20k 存檔接續)，另寫順序；chain_s123 等的是 `chain_(match2?|s42)\.sh`，換新名字要一起改

**陷阱**：
- seed 42 是辨色器 / 讀取窗口的開發資料，主要結果用 seed 123
- 等待迴圈不要用 `pgrep -f` 比對會出現在自己命令列裡的字串 (會比對到自己)；用 `kill -0 <pid>` 或 log 關鍵字
- 自訂訓練腳本若在 fork DataLoader 前用 LeRobotDataset 解碼影片，要清 `lerobot.datasets.video_utils._default_decoder_cache`
- 4 env rollout 不能和訓練同時跑 (VRAM)；1 env sim 啟動時可能讓訓練 `CUDA error: unknown error` (12-16 11:49)；不同 `--num_envs` 初始條件不同，不能配對
- matcher .pt 在 outputs/ (不進 git)；改 rollout.py 後要 Windows pull
- act_match 從 act_cst_v1 (真值目標訓練) 微調，固定區域是人給的空間先驗，報告要寫清楚
- 本機有未 push 的 commit (9bedad3 起)，push 要先問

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
| act_csp_cperm_v1 | csp + 顏色排列增強 (端到端) | chain_s42 | | |
| **act_match_ft_v1** | 結構化端到端：配對模組在迴圈內，動作 + 配對 loss，從 act_cst_v1 微調 40k，sorting_v1 | chain_s42 (第一個) | | |
| act_match_a0_v1 | 同上但隨機 matcher、只用動作 loss (訓練 match_acc 1.000) | chain_s42 | | - |
| matcher_v1 + act_cst | 學習式模組化 (hard 目標) | chain_s42 | | - |
| act_cst_v1 | state 加 9 維真值目標 (上限) | 50/50 | 50/50 | - |
| Visual-CST v1 / v2 | 手寫辨色 + cst (模組化) | 46/50 / chain_s42 | 43/50 / chain_s42 | 57/60，17/20 / chain_s42 |

### 主要發現
- 動作沒問題：cst 100%；Visual-CST v1 辨色全對的 146/146 集成功，失敗 = 渲染殘影造成的讀錯 (§12.22)
- 端到端 ACT 背場景：aux head 訓練 100%、新佈局 bridge 33%；公平 probe csp / aux2 bridge 約 44% (§12.21)
- 逐物件 probe (`outputs/latent/objprobe/`，§12.22)：凍結 ResNet18 layer4 + 共用比較頭新佈局 bridge 95%，layer3 100%，ROI 平均 RGB 90%；所以缺的是配對結構，不是 tower。codex 另指出 paired 還有「認場景 + 看一個箱子絕對顏色」捷徑 (`raw/advanced/codex_review_1216b.md`)
- 報告用語：不說 ACT 完全沒學到顏色；不說已證明 causal confusion；cf 以 20 場景為單位；act_match 要註明從真值目標策略微調、固定區域先驗

### 流程 (← 現在位置)
1-12. 任務、資料、cs / csp / cst / aux2、Visual-CST v1、cf、公平 probe ✔
13. 逐物件 probe、配對模組、殘影診斷、Visual-CST v2、dinov2、tower P3 ✔
14. act_match ft / a0 訓練 ✔；cperm 訓練 160k (chain_s42 會接續)
15. s42 評估 ← 進行中 (chain_s42，match_ft seen 第一個)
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
