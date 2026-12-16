# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 01:15，第 22 次對話結束；使用者開新對話繼續監測)

**這次的結果** (細節 experiment_log §12.24)：

| match_ft (結構化端到端 ACT) | 成功率 | 對照 |
|---|---|---|
| s42 seen | **50/50** | act_cs_v1 12/50、csp 17/50 (McNemar p < 0.001)；Visual-CST v1 46/50 (p 0.125)；cst 50/50 |
| s123 seen | **50/50** | csp 進行中 (01:10 時 10/28)、vcstfix 排隊中 |
| s123 heldout | **50/50** | csp、vcstfix 排隊中 |

- 使用者決定 (12-16 19:00)：seed 123 主要結果先跑、cperm 後補；加做 proposal 的「新顏色」和「2 個積木同色」測試 (3 個同色不做，環境和資料不重做)
- 新程式 (commit d4eb8d4)：`eval/toy_blocks_color_sorting_{novel,same_color}_eval.py`、rollout `--matcher_per_block`、`sorting.NOVEL_PALETTE`；pytest 202 過，**還沒在 sim 實跑過**
- 離線預檢：matcher 判斷三角形多半靠排除法 (去沒人用的箱子)，同色時三個積木全對只有 35%，錯的全是三角形。預測 sim 同色測試失敗集中在三角形
- 已教使用者怎麼向組員說明 (先比對顏色再動作；要提醒的限制：三角形排除法、從真值目標策略微調 + 固定區域、結構和換色增強的貢獻要等 cperm)

**正在跑** (setsid，不要停；第 22 次對話的監測已關掉，**新對話要重新接**)：
1. `chain_s123_main` (pid 3668354，log `/c/pai/adv/chain_s123_main.log`)：csp seen (00:33 開始) → csp heldout → vcstfix seen / heldout (估 04:20)
2. `chain_next` (pid 3668403，log `/c/pai/adv/chain_next.log`)：等上一條 → Windows pull → match_ft 新顏色 → match_ft 同色 (per-block) → cst 同色真值對照 (估 07:15) → cperm 160k 接續到 300k (估 11:45，log `outputs/train_act_csp_cperm_v1.log`) → cperm seen / heldout → a0 seen / heldout → cf match_ft / csp / cperm → cst seen / heldout，全部 seed 123 (估 20:30)
- 時間依據：成功率高的組約 45 分鐘，csp 這種常失敗的組約 65 分鐘

**監測與收結果的工具** (`notes/act/raw/advanced/`)：
- `watch_chain.sh <鏈 log> <鏈 pid> <要等的組名>`：該組跑完、出錯、鏈消失、25 分鐘沒動靜時結束並印出原因。用背景執行，例：`bash notes/act/raw/advanced/watch_chain.sh /c/pai/adv/chain_s123_main.log 3668354 csp_300k_seen_s123`。cperm 訓練期間鏈 log 不會動，會誤報停滯，那段改看訓練 log
- `collect_result.sh <組名...>`：jsonl 複製到 `outputs/rollout/fix/<組名>.jsonl`，印每個積木的結果和失敗集；配對比較再用 `paired_stats.py`

**接下來**：
1. csp / vcstfix s123 跑完：和 match_ft 逐集比較 (McNemar)，給使用者 seed 123 完整比較表；寫 §12.24，更新下面「每一組在測什麼」表
2. chain_next 開始時 (估 04:20) 確認 pull 成功、新顏色測試正常啟動；新設定失敗會很快退出並繼續下一組，要修好補跑。看錄影 (Windows `outputs/video/match_ft_{novel,same2}_s123`) 確認 4 種新顏色在畫面上分得開
3. 同色測試若如預測失敗在三角形：問使用者要不要只重訓 matcher (加同色增強或縮小三角形區域)，不重錄資料。若 cst 真值對照也失敗，就是動作 / 箱子大小的問題
4. 12-17 結束停止加實驗 (來不及就先砍 cst、cf csp)；12-18 起寫報告

**暫停 / 重啟**：先停兩條鏈的 bash，再到 Windows 端 `taskkill /PID <sim 的 cmd.exe> /T /F`。重啟時先把舊鏈 log 和沒跑完那組的 log 改名，再跑下面兩行 (跑完的組自動跳過)：
```
setsid nohup /c/pai/adv/chain_s123_main.sh 1 > /c/pai/adv/chain_s123_main.log 2>&1 < /dev/null &
setsid nohup /c/pai/adv/chain_next.sh <上一條的 pid> > /c/pai/adv/chain_next.log 2>&1 < /dev/null &
```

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
