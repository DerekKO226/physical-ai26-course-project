# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-14 17:00，第 14 次對話結束)

**這次做了什麼**：
- act_cs_v1 續訓 600k (中途被另一個專案的 GPU 程式擠掉，自動接回)：沒有改善。
- 錄了 sorting_val (40 集) 和 P1 成對資料 sorting_paired_v1 (300 集)，使用者看過關鍵畫面並同意，check 和資料驗證都 OK。
- 訓練了 act_csp_v1 (P1) 和 act_cst_v1 (P2)，各 300k。
- 用 sorting_val 做 probe：csp 有改善跡象 (§12.9-12.12)。
- 助教 12-14 公告修正了阻尼和 seeding，我已 merge 到本地 `act` (`81e3eae`，§12.13)。之前**所有 rollout 數字作廢**，包括 entry 200/200。不用重錄、不用重訓。
- 本地 `act` 最後一個 commit 是 `1e681db`，都沒有推。

**正在跑的東西** (setsid 啟動，不要停；一次只能一個 Isaac Sim)：
- `/c/pai/adv/chain_eval_fixed.sh`，log `/c/pai/adv/chain_eval_fixed.log`，原始檔在 `notes/act/raw/advanced/`。步驟：
  1. 等舊鏈 `chain_eval_csp_cst.sh` 的 csp seen 跑完 (約 17:05，舊阻尼，只當參考)，再停掉舊鏈。
  2. Windows pull，確認含 `81e3eae`。
  3. 對 entry 和 color sorting 評估任務各跑一次 `tests/sim/check_control_alignment.py` (失敗就 stop)。
  4. rollout，每組 50 集，seed 42、4 env、te：
     - `fix_{csp,cs,cst}_300k_seen_s42`
     - `fix_entry_v6_te_s{42,0,123,2026}`
     - `fix_{csp,cs,cst}_300k_heldout_s42`
  - 每步 log 在 `/c/pai/adv/<名稱>.log`，印 `all done` 就是完成，預估 12-15 04:00。
- 新 session 要重新掛 waiter (run_in_background)：等 `chain_eval_fixed.log` 出現 `all done|stop|failed`；也可以另外等第一個 `start fix_csp_300k_seen` 來確認 control check 過了。

**接下來**：
1. control check 過了以後，第一個 rollout 結束時先看 `num_rerenders_on_reset = 5` 和成功率是否合理。
2. 全部跑完後：
   - 每份 rollout log 跑 `python3 notes/act/raw/advanced/sorting_breakdown.py <jsonl>`。jsonl 在 Windows `outputs\rollout\`，log 裡有 `per-episode log:` 那一行，複製到 `outputs/rollout/fix/`。
   - **驗證 seeding**：比對 csp / cs / cst seen 三份 log 每集的 `factors` (物件位置、光照、顏色) 是否完全相同。
   - 結果寫 §12.14。
3. 拿新的 entry 4 seed 結果，和舊的 200/200 比較。若下降，在新設定下比 te / nas (只評估)。
4. 和使用者討論後續：
   - csp 要不要練更久 (probe 200k→300k 還在進步)
   - 資料量實驗
   - 報告

**要使用者決定的事** (已問，還沒回)：
- 組上 fork 的 `main` / `ACT-Eric` 要不要 push。上游修正也會影響組員的 SmolVLA；要等他和組員協調，還是由我推 `ACT-Eric`。
- 資料量實驗的資料量 (之後)。

**馬上會踩到的陷阱**：
- waiter / pgrep 的指令列不要含被 kill 的關鍵字 (`pkill -f` 會殺到自己的 waiter)；`pgrep -f` 要用 `^/bin/bash /c/pai/...` 錨定，否則會比對到 waiter 本身的 bash -c。
- 測試用 `.venv/bin/python -m pytest -q tests` (不要 `make test`)。
- cst 評估要加 `--state_sorting_target`。
- 解讀 probe / 放對比例時要分積木看：bridge 亂選 33%，cylinder 只要避開已放的箱子就有 50%。

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT；組員做 SmolVLA
- Entry：act_v6 + te k 0.01 (experiment_log §10-11)，舊結果 4 seed 200/200 **已作廢** (阻尼不一致)，重測中 (§12.13)。舊版推在組上 fork `ACT-Eric`
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功條件 + 評估條件、自製環境、改 pipeline、擴充 ontology 資料驗證並驗證資料集

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每集抽 3 色；3 個箱子位置固定、顏色另排；放進同色箱子。保留 4 組顏色組合 (`sorting.HELDOUT_COLOR_SETS`) 不進示範。只做 ACT；每集 2425 幀 (§12.2-12.4)

### 每一組在測什麼
| 模型 | 資料 | 測什麼 | 狀態 |
|---|---|---|---|
| act_cs_v1 | sorting_v1 300 集 (每集佈局都不同) | 基準：能不能從影像學會比對顏色 | 選箱約等於亂選，是死記 (§12.7-12.9)；600k 沒改善 |
| act_csp_v1 (P1，主線) | sorting_paired_v1：100 佈局 × 3 集，同佈局只換顏色分配 (拉丁方陣)，和 v1 只差這個變因 | 去掉位置 / 光照捷徑後會不會看顏色 | 300k 練完，重評中 |
| act_cst_v1 (P2，保底) | sorting_v1_tgt：state 多 9 維目標箱子 one-hot | 上限參考 (繞過比對顏色，保留組合沒意義) | 300k 練完，重評中；rollout 加 `--state_sorting_target` |
| P0 | sorting_val 40 集 (seed 5) | 離線初篩 (`raw/advanced/probe_val.sh`、`latent_shortcut.py`) | 完成 |

### 流程 (← 現在位置)
1-9. 任務、state machine、驗證工具、sorting_v1、act_cs_v1 訓練評估與診斷 ✔ (§12.2-12.8)
10. 改善：600k ✔、P0 ✔、P1 錄製 + 訓練 ✔、P2 訓練 ✔ (§12.9-12.12)
11. **← 合併課程修正後重新評估全部模型 (§12.13，chain_eval_fixed)**
12. 之後：評估三層 (見過 / 保留 / 第 7 種顏色還沒做)、資料量實驗、報告

### 評估設計 (使用者同意)
- 見過組合 `eval/toy_blocks_color_sorting_eval.py`；保留組合 `eval/toy_blocks_color_sorting_heldout_eval.py`
- 設定：te k 0.01 (config `temporal_ensemble_coeff`、`n_action_steps=1`)、rerender 5、seed 42、4 env、50 集。修正後每集初始條件 (位置、光照、顏色) 只由 seed + 集數決定，各模型面對同一組題目
- 指標：成功率 (Wilson CI) + 每個積木 抬起 / 放對 / 放錯 / 沒進箱 (`raw/advanced/sorting_breakdown.py`)；放對比例分積木看
- 資料驗證：`store.py verify` 三軸 (`my_specs/color_sorting/*.ttl`)，sorting_v1 和 sorting_paired_v1 都 met (§12.6、§12.11)

### 重要數字 (修正前的 rollout 都作廢，只留離線數字)
- probe sorting_val，z=0 選對箱子 (`outputs/latent/probe_val_*.log` 的 `z=0 bin` 欄)：bridge cs_v1 300k 33%、csp 300k 42%；cylinder 51% / 62%；全部 50% / 57%；csp 100k / 200k 全部 49% / 51% (§12.12)
- probe sorting_test (8 集)：cs_v1 300k-600k 34-40% (§12.9)
- 速度：單獨訓練約 8.5 steps/s (300k 約 10 小時)，兩個同時約 5.3 + 4.4；4 env 錄製約 30 集/小時；4 env rollout 50 集約 1 小時

### 決定 (仍有效)
- 300 集、300k、每 20k 存 checkpoint；Color Assignment 軸門檻：每色 >= 30、每組 >= 10 (使用者 12-11)
- 改善方案 P0 → P1 主線、P2 保底 (使用者 12-12 22:40)；P1 正式錄製前要先看關鍵畫面 (`raw/advanced/csp_test_layout*.jpg`，使用者 12-13 同意)
- 4 env 錄製 / rollout 不能和訓練同時跑 (VRAM)；兩個訓練可以同時
- 資料量實驗：各自從頭練，資料量之後再定
- 一次只改一個變因；新示範要先測試錄製並給使用者看；每一步對照 entry 經驗 (§9-11)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置 (鏈結束前就排好下一步)；不再提供資訊的實驗可以停 (要先問)
- 本地 `act` commit 不推 (push 要問使用者)；commit 不加 co-author

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin、不能邊 rollout 邊訓練)；改 .sh 不能改正在跑的，要另起一條鏈
- 這台機器有其他專案也用 GPU (例：`~/VSCode/Edge-AI/Hackathon` 的 grader.py，12-13 擠掉訓練)；新鏈用 `raw/advanced/gpu_wait.sh <MiB>` 等 VRAM。別人的程式不要關，告訴使用者
- merge 上游時 git 可能「沒有衝突」卻合錯位置 (§12.13)，要讀合併後的函式
- 現有示範錄製時沒有 rerender，每集前 3-10 幀有殘影 (§12.10)；之後再錄會多一個差異
- LeRobot 預設影像增強含 hue / saturation，用在本任務會破壞顏色線索
- experiment_log 用中文寫
