# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-15 00:00，第 17 次對話)

**這次做了什麼** (細節在 experiment_log §12.14-12.16)：
- 修正後 seen：cs 12/50、csp 17/50、**cst 50/50**；entry act_v6 te s42 **50/50**。三份 seen 初始條件 50/50 相同。
- 用 herdr 叫 codex (tab 2，pane `wC:p2`) 審查；我重算、讀程式確認後，使用者 23:40 決定：aux 兩個問題都修 (v2)、做 Visual-CST、做反事實評估、拿掉 csp 600k。
- 「答案不是偏好箱子時等於亂選」的基準錯了，已在 §12.14 修正 (permutation test：csp p = 0.0014)。
- 新程式：aux v2 (`train_act_aux.py`)、反事實評估 (`eval/toy_blocks_color_sorting_counterfactual_eval.py`、`counterfactual_breakdown.py`)、Visual-CST (`scripts/advanced/visual_sorting_target.py` + model npz、rollout `--visual_sorting_target`)。191 個測試 (另跑 `tests/test_visual_sorting_target.py`)。Visual-CST 離線在沒參與擬合的資料上約 99% 全對。
- 本地 `act` 到 `f6ae10c`，這次的 commit 都沒推。

**正在跑的東西** (setsid，依序等前一條；一次只能一個 Isaac Sim；rollout 和訓練不能同時)：
1. `chain_eval_fixed.sh` (log `chain_eval_fixed.log`)：剩 entry s0/123/2026 → csp/cs/cst heldout。23:34 起在 `gpu_wait`：Windows 上的遊戲 (SilverPalace) 佔約 7 GB。不要關使用者的程式。
2. `chain_vcst.sh`：Windows pull → vcst seen / heldout (50 集)、cf_vcst (60 集)。
3. `chain_aux2.sh`：act_csp_aux_v2 300k (log `outputs/train_act_csp_aux_v2.log`，`aux:` 行有 l1 / kld / aux_acc) → aux2 seen / heldout。
4. `chain_cf.sh`：cf_csp_300k、cf_aux2_300k (60 集)。
- 每條鏈的原始檔在 `notes/act/raw/advanced/`，執行的是 `/c/pai/adv/` 的複本；每步 log 在 `/c/pai/adv/<run>.log`，印 `all done` 就是完成。
- 新 session 重新掛 waiter (run_in_background)：各鏈 log 出現 `all done`，或 `pgrep -f '^/bin/bash /c/pai/adv/<chain>.sh'` 消失。重排鏈時要先起被等的那條 (否則等待的那條會以為它結束了)。

**接下來**：
1. 每份 jsonl (log 的 `per-episode log:`，Windows `C:\pai\physical-ai26-course-project\outputs\rollout\`) 複製到 `outputs/rollout/fix/<run>.jsonl`，跑 `sorting_breakdown.py`、`compare_factors.py fix_csp_300k_seen_s42.jsonl <其他>`；cf 跑 `counterfactual_breakdown.py`。
2. entry 4 seed 結果補 §12.14，更新 HF README (`hf upload Eric-Hong/act-toyblocks-entry README.md`) 和 `ACT-Eric` 的 README (推之前問)。
3. vcst：看 `visual_target_right` 的比例 (辨色在模擬器上的正確率) 和成功率，和 cst 50/50 比；辨色錯的集數看影像找原因。
4. aux2：`aux_acc` (z=0、分岔前) 要上升，l1 不要比 csp 差太多 (`outputs/train_act_csp_v1.log`)，kld 不要變大。rollout 後和 csp 逐集配對比較，寫 §12.17。
5. cf 三個模型都出來後寫反事實結果 (每個積木三集全對 / 三集同一箱子)。
6. 報告：使用者說等實驗做到一定程度再寫 (12-22 截止)。

**使用者決定 (12-14 20:00)**：
- push：`act` 已推到組上 fork `ACT-Eric` (`c4620e9`，README 加了「舊數字作廢」的註記和 HF 連結)。組上 `main` 已由組員合併助教修正，我們沒有東西要推；本地 `main` 已快轉到 `origin/main`。之後 push 仍要先問。
- 資料量實驗：不做。
- 報告大綱：先不擬，等實驗做到一定程度再寫。
- 新 entry 數字出來後，`ACT-Eric` 的 README 數字也要改 (要推時再問)。

**馬上會踩到的陷阱**：
- Windows 上 sim 一律不加 `--headless`。
- 離線工具 (`feature_probe.py`、`latent_shortcut.py`) 就算用 CPU，也會佔 GPU 記憶體，會讓 `gpu_wait.sh 3500` 卡住。要和 rollout 同時跑時，前面加 `CUDA_VISIBLE_DEVICES=""`。
- waiter / pgrep 的指令列不要含被 kill 的關鍵字；`pgrep -f` 要用 `^/bin/bash /c/pai/...` 錨定。
- 測試用 `.venv/bin/python -m pytest -q tests` (不要 `make test`)；cst 評估要加 `--state_sorting_target`。
- 解讀放對比例要分積木、也要分答案箱子看 (位置偏好會讓放對比例看起來高於 33%)。

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT；組員做 SmolVLA
- Entry：act_v6 + te k 0.01 (experiment_log §10-11)，舊結果 4 seed 200/200 **已作廢** (阻尼不一致)，重測中 (§12.13)。舊版推在組上 fork `ACT-Eric`
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功條件 + 評估條件、自製環境、改 pipeline、擴充 ontology 資料驗證並驗證資料集

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每集抽 3 色；3 個箱子位置固定、顏色另排；放進同色箱子。保留 4 組顏色組合 (`sorting.HELDOUT_COLOR_SETS`) 不進示範。只做 ACT；每集 2425 幀 (§12.2-12.4)
- 和組上 proposal (`docs/Group4_advanced_proposal.pdf`) 的關係 (使用者 12-14)：我們是基本難度，參數差異不用一致；SmolVLA 組員另外做，不用我們的資料；ACT 繼續改善，不改成 VLA

### 每一組在測什麼
| 模型 | 資料 | 測什麼 | 狀態 |
|---|---|---|---|
| act_cs_v1 | sorting_v1 300 集 (每集佈局都不同) | 基準：能不能從影像學會比對顏色 | 選箱約等於亂選，是死記 (§12.7-12.9)；600k 沒改善 |
| act_csp_v1 (P1，主線) | sorting_paired_v1：100 佈局 × 3 集，同佈局只換顏色分配 (拉丁方陣)；注意獨立佈局也從 300 減到 100 (混淆變因) | 去掉位置 / 光照捷徑後會不會看顏色 | 300k seen 17/50，有位置偏好但和答案有關 (permutation p = 0.0014，§12.14)；600k 取消 (使用者 12-14) |
| act_csp_aux_v2 (主線) | sorting_paired_v1 + 輔助 loss v2 (z=0、分岔前) + 關鍵幀加權 (`scripts/advanced/train_act_aux.py`) | 直接監督「看顏色」能不能學會 | chain_aux2 (§12.16) |
| Visual-CST | act_cst_v1 + 前視角辨色模組 (`scripts/advanced/visual_sorting_target.py`) | 模組化視覺 + ACT，報告分開列 | 離線約 99%；chain_vcst (§12.16) |
| act_cst_v1 (P2，保底) | sorting_v1_tgt：state 多 9 維目標箱子 one-hot | 上限參考 (繞過比對顏色，保留組合沒意義) | 300k 練完，重評中；rollout 加 `--state_sorting_target` |
| P0 | sorting_val 40 集 (seed 5) | 離線初篩 (`raw/advanced/probe_val.sh`、`latent_shortcut.py`) | 完成 |

### 流程 (← 現在位置)
1-9. 任務、state machine、驗證工具、sorting_v1、act_cs_v1 訓練評估與診斷 ✔ (§12.2-12.8)
10. 改善：600k ✔、P0 ✔、P1 錄製 + 訓練 ✔、P2 訓練 ✔ (§12.9-12.12)
11. 合併課程修正後重新評估全部模型 (§12.13-12.14，chain_eval_fixed)，進行中
12. **← 改善 ACT：特徵探測 ✔；codex 審查後 (§12.16)：aux v2、Visual-CST、反事實評估 (chain_vcst / chain_aux2 / chain_cf)**
13. 之後：報告 (12-17 起，使用者說等實驗做到一定程度再寫)；資料量實驗不做 (使用者 12-14)。proposal 的新顏色 / 同色測試不做 (使用者 12-14：我們是基本難度)

### 評估設計 (使用者同意)
- 見過組合 `eval/toy_blocks_color_sorting_eval.py`；保留組合 `eval/toy_blocks_color_sorting_heldout_eval.py`
- 設定：te k 0.01 (config `temporal_ensemble_coeff`、`n_action_steps=1`)、rerender 5、seed 42、4 env、50 集。修正後每集初始條件 (位置、光照、顏色) 只由 seed + 集數決定，各模型面對同一組題目
- 指標：成功率 (Wilson CI) + 每個積木 抬起 / 放對 / 放錯 / 沒進箱 (`raw/advanced/sorting_breakdown.py`)；放對比例分積木看
- 資料驗證：`store.py verify` 三軸 (`my_specs/color_sorting/*.ttl`)，sorting_v1 和 sorting_paired_v1 都 met (§12.6、§12.11)

### 重要數字 (修正前的 rollout 都作廢，只留離線數字)
- 修正後 rollout：csp 300k seen 17/50 (CI 22-48%)，放對 52%；bridge 答案非 bin_3 時 11/33 (§12.14)
- 特徵探測 (sorting_val，enc_state 線性讀目標箱子)：bridge cs_v1 42% / csp 55%，全部 66% / 76% (§12.15)
- 分岔點：夾起後約 130 幀；夾爪時序每集 345 / 775 / 1155 / 1585 / 1965 / 2395
- probe sorting_val，z=0 選對箱子 (`outputs/latent/probe_val_*.log` 的 `z=0 bin` 欄)：bridge cs_v1 300k 33%、csp 300k 42%；cylinder 51% / 62%；全部 50% / 57%；csp 100k / 200k 全部 49% / 51% (§12.12)
- probe sorting_test (8 集)：cs_v1 300k-600k 34-40% (§12.9)
- 速度：單獨訓練約 8.5 steps/s (300k 約 10 小時)，兩個同時約 5.3 + 4.4；4 env 錄製約 30 集/小時；4 env rollout 50 集約 1 小時

### 決定 (仍有效)
- 300 集、300k、每 20k 存 checkpoint；Color Assignment 軸門檻：每色 >= 30、每組 >= 10 (使用者 12-11)
- 改善方案 P0 → P1 主線、P2 保底 (使用者 12-12 22:40)；P1 正式錄製前要先看關鍵畫面 (`raw/advanced/csp_test_layout*.jpg`，使用者 12-13 同意)
- 4 env 錄製 / rollout 不能和訓練同時跑 (VRAM)；兩個訓練可以同時
- 一次只改一個變因；新示範要先測試錄製並給使用者看；每一步對照 entry 經驗 (§9-11)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置 (鏈結束前就排好下一步)；不再提供資訊的實驗可以停 (要先問)
- push 要先問使用者 (12-14 已推一次到 `ACT-Eric`)；commit 不加 co-author

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin、不能邊 rollout 邊訓練)；改 .sh 不能改正在跑的，要另起一條鏈
- 這台機器有其他專案也用 GPU (例：`~/VSCode/Edge-AI/Hackathon` 的 grader.py，12-13 擠掉訓練)；新鏈用 `raw/advanced/gpu_wait.sh <MiB>` 等 VRAM。別人的程式不要關，告訴使用者
- merge 上游時 git 可能「沒有衝突」卻合錯位置 (§12.13)，要讀合併後的函式
- 現有示範錄製時沒有 rerender，每集前 3-10 幀有殘影 (§12.10)；之後再錄會多一個差異
- LeRobot 預設影像增強含 hue / saturation，用在本任務會破壞顏色線索
- experiment_log 用中文寫
