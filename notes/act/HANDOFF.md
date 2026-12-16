# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-16 19:10，第 22 次對話進行中)

**這次做了什麼** (細節 experiment_log §12.24)：
- **match_ft s42 seen 50/50** (act_cs_v1 12/50、csp 17/50，McNemar p < 0.001；Visual-CST v1 46/50 p 0.125；cst 50/50)。已報告使用者
- 使用者決定：seed 123 主要結果先跑、cperm 後補；加做 proposal 的新顏色和「2 個積木同色」測試 (3 個同色不做，環境和資料不重做)
- 新程式 (commit d4eb8d4)：`eval/toy_blocks_color_sorting_{novel,same_color}_eval.py`、rollout `--matcher_per_block`、`sorting.NOVEL_PALETTE`；pytest 202 過，**還沒在 sim 實跑過**
- 離線預檢：matcher 對三角形用排除法，同色時三角形多半去空箱子 (逐積木三個全對只有 35%)。預測 sim 同色測試失敗集中在三角形

**全部暫停 (12-16 20:23，使用者有其他事)**：兩條鏈和模擬都停了，GPU 已讓出。進度：
- match_ft s123 seen **50/50** (19:50 完，`outputs/rollout/fix/match_ft_40k_seen_s123.jsonl`)；match_ft s123 heldout 停在 32/32，不完整，要整組重跑
- cperm 訓練仍在 160k

**使用者說可以繼續後，照這個重啟** (跑完的組會自動跳過)：
```
setsid nohup /c/pai/adv/chain_s123_main.sh 1 > /c/pai/adv/chain_s123_main.log 2>&1 < /dev/null &
setsid nohup /c/pai/adv/chain_next.sh <上一條的 pid> > /c/pai/adv/chain_next.log 2>&1 < /dev/null &
```
1. `chain_s123_main`：seed 123，match_ft heldout → csp → vcstfix 的 seen + heldout (約 5 小時，每組約 1 小時內)
2. `chain_next`：Windows pull → 新顏色 / 同色 / 同色真值對照 (約 3 小時) → cperm 160k 到 300k (約 4.5 小時) → cperm、a0 seen / heldout、cf match_ft / csp / cperm、cst seen / heldout，全部 seed 123 (約 9 小時)
- 監測「停滯」時只看鏈目前啟動的那個 log，不要用 `*_s123.log` (會比對到舊的 chain_s123.log)

**接下來**：
1. 每組結果：jsonl 從 Windows `outputs/rollout/` 複製到 `outputs/rollout/fix/<名稱>.jsonl`，跑 sorting_breakdown / paired_stats，寫 §12.24，更新「每一組在測什麼」表
2. chain_next 開始時確認它 的 pull 和新顏色測試有正常啟動 (新設定第一次在 sim 跑；失敗會很快退出並繼續下一個，要補跑)；看錄影確認 4 種新顏色在畫面上分得開
3. 同色測試若如預測失敗在三角形：問使用者要不要只重訓 matcher (加同色增強或縮小三角形區域)，不重錄
4. 12-17 結束停止加實驗，12-18 起寫報告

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
- 我們是 proposal 的基本難度 (使用者 12-14)；proposal §6 的新顏色、2 個積木同色測試已加做 (使用者 12-16 19:00)；3 個同色不做，寫成限制

### 每一組在測什麼 (修正後評估，seed 42，te k 0.01；jsonl 在 `outputs/rollout/fix/`)
| 模型 | 方法 | seen | heldout | cf (60 集 / 20 場景) |
|---|---|---|---|---|
| act_cs_v1 | 端到端，sorting_v1 300 場景 | 12/50 | 9/50 | - |
| act_csp_v1 | 端到端，sorting_paired_v1 (100 場景 × 3 拉丁方陣) | 17/50 | 13/50 | 22/60，2/20 |
| act_csp_aux_v2 | csp + aux loss | 17/50 | 12/50 | 23/60，2/20 |
| act_csp_cperm_v1 | csp + 顏色排列增強 (端到端) | s123 (訓練待接續) | s123 | s123 |
| **act_match_ft_v1** | 結構化端到端：配對模組在迴圈內，動作 + 配對 loss，從 act_cst_v1 微調 40k，sorting_v1 | **50/50** (s123 也是 50/50) | s123 | s123 |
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
