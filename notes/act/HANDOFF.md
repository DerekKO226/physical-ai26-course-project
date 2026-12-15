# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-15 12:40，第 18 次對話結束)

**這次做了什麼** (細節 experiment_log §12.14、§12.17)：
- 修正後結果全部出來 (seed 42、50 集)：entry act_v6 te 4 seed **200/200**；cs seen 12 / heldout 9；csp 17 / 13；cst 50 / 50。heldout permutation p：cs 0.33、csp 0.087
- **cf_csp 300k 22/60**，積木放對 94/180 (52%，顏色無關期望 33%)：只換箱子顏色時 csp 的選擇會跟著動，但不穩定 (60 組積木 × 場景：三集全對 10、只看位置 14)
- HF README 改成修正後 200/200；`ACT-Eric` README 只在本地改 (`0f6cf81`)。**使用者說不用推**
- 新工具 `raw/advanced/paired_stats.py` (permutation + McNemar)；`counterfactual_breakdown.py` 場景一致檢查改容差 (float32 雜訊)
- 鏈等待條件 bug (grep `all done` 抓到下游鏈轉印的行)：08:03 vcst / aux2 / cf 同時啟動，vcst seen 崩潰、cf_aux2 被跳過。12:32 使用者同意停 chain_vcst，改起 `chain_rest.sh` (用 `pgrep` 等)

**正在跑的東西** (setsid，不要停；log 在 `/c/pai/adv/`)：
1. `chain_aux2`：act_csp_aux_v2 訓練 (log `outputs/train_act_csp_aux_v2.log`)，12:30 在 89k / 300k，約 **20:00** 結束 → 轉到 Windows → rollout `aux2_csp_300k_seen_s42`、`aux2_csp_300k_heldout_s42`，最後印 `all done`
2. `chain_rest`：等 chain_aux2 行程消失 → `vcst_300k_seen_s42`、`vcst_300k_heldout_s42`、`cf_vcst_300k_s42` (60 集) → `cf_aux2_300k_s42` (60 集)，最後印 `chain_rest finished`。預估 aux2 rollout 約 22:00 結束，chain_rest 約 12-16 02:00 結束
- 新 session 重掛 waiter：**只用 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'` 判斷結束**；單個 rollout 看該鏈 log 的 `end <run>` 行

**接下來**：
1. 每個 rollout：`/c/pai/adv/<run>.log` 的 `per-episode log:` (在 `/c/pai/physical-ai26-course-project/outputs/rollout/`) 複製到 `outputs/rollout/fix/<run>.jsonl`；跑 `sorting_breakdown.py`、`compare_factors.py`、`paired_stats.py` (和 csp 同 split 配對)；cf 跑 `counterfactual_breakdown.py`
2. aux2：`aux:` 行 aux_acc 已 0.997 (訓練資料)；看 rollout 是否勝過 csp (seen 17、heldout 13、cf 22/60)，逐集 McNemar
3. vcst：progress 的 `visual_target_right` (模擬器上辨色正確率) 和成功率，對照 cst 50/50
4. 寫 §12.18 (aux2、vcst、三個 cf 比較)。報告等實驗做到一定程度再寫 (使用者)

**要使用者決定的事**：無。

**馬上會踩到的陷阱**：
- 鏈的等待條件不要 grep `all done` (各鏈會把上游 log 的最後一行印進自己的 log)
- 離線工具前面加 `CUDA_VISIBLE_DEVICES=""`；Windows 上 sim 不加 `--headless`
- 使用者的遊戲 (SilverPalace) 佔約 7 GB GPU，開著時鏈卡在 `gpu_wait`；兩個 sim 或 sim + 訓練同時跑會 CUDA error

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT；SmolVLA 由組員另外做，不用我們的資料
- Entry：act_v6 + te k 0.01 (experiment_log §10-11)；權重在 HF 公開 repo `Eric-Hong/act-toyblocks-entry`；修正前的 200/200 作廢，重測中 (s42 已 50/50，§12.14)
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功 / 評估條件、自製環境、改 pipeline、擴充 ontology 驗證資料集

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每集抽 3 色；3 個箱子位置固定、顏色另排；放進同色箱子。保留 4 組顏色組合 (`sorting.HELDOUT_COLOR_SETS`) 不進示範 (= 見過的顏色、新的三色組合，不叫 unseen color)。每集 2425 幀
- 我們是 proposal (`docs/Group4_advanced_proposal.pdf`) 的基本難度；參數差異不用一致；不改成 VLA (使用者 12-14)

### 每一組在測什麼
| 模型 | 資料 / 方法 | 測什麼 | 狀態 (修正後評估) |
|---|---|---|---|
| act_cs_v1 | sorting_v1 300 集 | 基準 | seen 12/50 (§12.14)；600k 離線沒改善 |
| act_csp_v1 | sorting_paired_v1：100 佈局 × 3 集拉丁方陣 (獨立佈局也從 300 減到 100，混淆變因) | 去掉位置捷徑後會不會看顏色 | seen 17/50；有位置偏好，但選擇和答案有關 (permutation p = 0.0014)；vs cs McNemar p = 0.33 |
| act_csp_aux_v2 | csp + aux loss v2 (z=0 encoder、只算分岔前) + 關鍵幀 ×3 (`scripts/advanced/train_act_aux.py`) | 直接監督看顏色 | chain_aux2 |
| act_cst_v1 | state 多 9 維目標箱子 one-hot (真值) | 上限：給足資訊時動作夠不夠 | seen **50/50** |
| Visual-CST | act_cst_v1 + 前視角辨色 (`scripts/advanced/visual_sorting_target.py`，rollout `--visual_sorting_target`) | 模組化視覺 + ACT，報告分開列 | 離線六色全對 sorting_val 39/40、paired 298/300；chain_vcst |

### 流程 (← 現在位置)
1-10. 任務、驗證工具、錄製、cs / csp / cst 訓練與離線診斷 ✔ (§12.2-12.12)
11. 合併課程修正後重新評估 (§12.13-12.14，chain_eval_fixed) ✔
12. codex 審查後的改善 (§12.16-12.17)：cf_csp ✔；aux v2 訓練 → rollout (chain_aux2) → Visual-CST、cf_vcst、cf_aux2 (chain_rest) ← 進行中
13. 寫 §12.18 結果 (aux2、vcst、三個 cf)；報告 (使用者：等實驗做到一定程度再寫)。不做：資料量實驗、proposal 的新顏色 / 同色測試、csp 600k

### 評估設計
- seen `eval/toy_blocks_color_sorting_eval.py`、heldout `..._heldout_eval.py`、反事實 `..._counterfactual_eval.py` (每 3 集同場景，只輪換箱子顏色；60 集 = 20 場景)
- te k 0.01、rerender 5、seed 42、4 env、50 集；初始條件只由 seed + 集數決定 (已驗證三份 seen 50/50 相同)，可逐集配對 (McNemar)
- 指標：成功率 (Wilson CI)、每積木放對 / 放錯、**分答案箱子看**、位置偏好用 permutation test (打亂答案) 當基準，不用 33%
- 資料驗證：`store.py verify` 三軸，sorting_v1 / paired_v1 都 met (§12.6、§12.11)

### 重要數字 (修正前的 rollout 都作廢)
- seen / heldout：cs 12 / 9、csp 17 / 13 (seen CI 22-48%，放對 52%)、cst 50 / 50 (`outputs/rollout/fix/fix_*_s42.jsonl`)；entry act_v6 te 200/200
- 反事實：cf_csp 22/60，積木放對 52% (顏色無關期望 33%)
- permutation (§12.14)：csp 成功 17 vs 期望 8.6 (p 0.0014)；cs 12 vs 7.5 (p 0.05)
- 特徵探測 enc_state 讀目標箱子 (sorting_val)：bridge cs 42% / csp 55% (§12.15)
- 分岔點：夾起後約 130 幀；夾爪時序 345 / 775 / 1155 / 1585 / 1965 / 2395
- 速度：訓練 300k 約 10 小時；4 env rollout 50 集約 1-1.5 小時

### 決定 (仍有效)
- 300 集、300k、每 20k 存 checkpoint；一次只改一個變因；每步對照 entry 經驗 (§9-11)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；不再提供資訊的實驗可以停 (先問)
- push 要先問 (12-14 推過 `ACT-Eric`；12-15 使用者說本地的更新不用推)；commit 不加 co-author；組上 `main` 由組員維護
- 4 env rollout 不能和訓練同時跑；兩個訓練可以同時

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin)；鏈的原始檔在 `notes/act/raw/advanced/`，執行的是 `/c/pai/adv/` 的複本
- GPU 也被其他程式用 (Windows 遊戲、`~/VSCode/Edge-AI/Hackathon`)；用 `gpu_wait.sh`，別人的程式不要關，告訴使用者
- merge 上游可能合錯位置 (§12.13)；示範錄製時沒有 rerender，前 3-10 幀有殘影
- LeRobot 預設影像增強含 hue / saturation，會破壞顏色線索
- 測試 `.venv/bin/python -m pytest -q tests` (約 2 分鐘，超過 Bash 預設 timeout，用背景或加 timeout)
- experiment_log 用中文寫
