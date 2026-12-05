# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材，§9 是最新的)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

**時間一律用臺灣時間 (UTC+8) 報給使用者**；log 裡的時間戳多半是 UTC (`date -u`)，回報時要換算。
最後更新：2026-12-06 07:05 臺灣時間 (第 5 次對話進行中)

---

## 1. 現況

**正在跑**：v2 正式錄製 `toyblocks_v2_extra` (Windows，seed 2、4 env、`--num_demos 152` = 38 輪，每輪約 8.3 分鐘)。
06:20 開始，**預計約 11:40 完成**。進度：`grep -a "success\." /c/pai/gen_v2_extra.log | tail -1`；結束時 log 有 `Completed all 152 episodes`。
這是從上一個對話的背景工作啟動的 (WSL bash 呼叫 cmd.exe)，新對話不會收到完成通知，要自己看 log；停止方法見 §3。

**排在錄製之後** (第 5 次對話啟動)：`/c/pai/chain10.sh` (log `/c/pai/chain10.log`)，等錄製程序結束後依序跑：A/B/C 三個短的 render_check (每步渲染、on-demand 3、rerender 1)，D act_v1 nas50 on-demand 3 50 eps，E act_v1 nas50 `--rerender_on_reset 1` 50 eps (每步渲染)。約 1.5 小時。設計與目前發現見 experiment_log §9.8。
使用者決定 (12-06 早上)：按需渲染繼續除錯；rerender 當實驗測 (主要評估維持 0，因為排行榜大概也是 0)；v3 不用先看 GUI，錄前幾個 episode 後給使用者看停留時的腕部畫面。
**chain10 E 結果出來後**：使用者會向助教詢問 rerender 問題 (先告知隊友)；由我起草訊息，附 E 的成功率對比與 trace 實例 (§9.9)，語言先問使用者。

**主要結果** (rollout 一律用評估檔、`--seed 42`；細節 experiment_log §6-9)：

| 實驗 | 成功率 (50 eps) | 重點 |
|---|---|---|
| act_v0 (預設錄製分布) | 0/50 | 評估位置覆蓋 0% |
| act_v1 (依評估修正分布，47 eps)，n_action_steps 100 | 5/50 | |
| act_v1 + temporal ensembling | 17/50、19/50 | 抖動消失但失敗型態不變 |
| **act_v1 + nas50** | 19/50、20/50、26/50 → **65/150 = 43%** | **目前最佳** |
| act_v1 + nas25 | 0/50、1/50 | |
| act_v1_aug (顏色 augmentation) + nas50 | 23/50 | **沒幫助**，暗光 4/19 (act_v1 同光照 8/19) (§9.3) |

**已知的失敗原因** (§8.5-8.8)：第一次夾取定位不準 (夾空的手偏 2-6 cm，示範上限約 2-3 cm)，夾空後照示範節奏重試、不修正。抖動不是瓶頸；暗光較差但不是亮度不變性問題。

**第 4 次對話完成的事** (§9)：
- **v3 state machine (低處停留對準)**：手停在方塊上方 0.17 m (約比夾取高 6 cm)、停 60 步、1 mm/step 下降 60 步；開啟對準時接近目標加每個方塊的 xy 偏移，讓閉合位置與舊示範相同 (沒加之前 green 20/32 夾空)。修正後診斷 **32/32** (§9.4、9.7)。預設關閉，v0-v2 行為不變
- v2 多 env 錄製測試通過 (§9.5)
- **加速** (§9.2、9.6)：rollout policy 佇列優化 (等價，1.24x)；按需渲染 `--render_on_demand` 3.4x 但**影像正確性未驗證，不能用於正式評估** (`--render_check` 的對照組失敗，檢查本身讀不到新畫面)；訓練 bf16 只快約 10%、加 worker 無效 → **訓練維持 fp32**

## 2. 背景與使用者偏好

- 課程：NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；主題是 evaluation feedback loop。小組選 Toy Blocks，我們負責 **ACT**。報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 本地分支 `act`，**不推到 GitHub**；不用 HF / W&B (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)；commit 不加 AI co-author
- 使用者在意速度：長工作排成背景鏈 (`/c/pai/chain*.sh`)，GPU 不要閒著；不再提供資訊的實驗可以停
- 方向：先提升「第一次就夾中」；夾空後補救 (DAgger 式修正) 之後再說。**一次只改一個變因**
- 授權 (2026-12-06 凌晨)：v3 正式錄製在診斷 32/32、高度符合、錄製縮圖檢查過後就可以錄 (已滿足前兩項；縮圖在錄 v3 前幾個 episode 後檢查)。使用者可能想先在 GUI 看 v3 動作，**開錄 v3 前先問一聲**
- 待使用者決定：按需渲染要不要繼續除錯 (我建議先擱置)；`num_rerenders_on_reset = 0` 造成每輪第一次推論看到上一輪最後畫面 (§9.2)，要不要修 (會改變評估條件)

## 3. 環境 (重要，別重新摸索)

| 用途 | 位置 | 環境 |
|---|---|---|
| 改 code、訓練、資料驗證、分析 | WSL: `~/VSCode/Physical-AI/Final_Project/physical-ai26-course-project` (主 repo) | `.venv` (`make install-gen`；torch cu128) |
| 錄製、rollout、state machine 診斷 (需要 Isaac Sim) | Windows: `C:\pai\physical-ai26-course-project` (第二份 clone) | `.venv-sim` |

- **WSL2 不能跑 Isaac Sim**。WSL 裡 C 槽在 **`/c`** (不是 `/mnt/c`)。
- 從 WSL 呼叫 Windows：`cd /c/pai && cmd.exe /c "C:\pai\sim.cmd <script> <args>" > /c/pai/xxx.log 2>&1` (Bash `run_in_background`)
  - 參數含引號或大括號時寫成 `.cmd` 檔再執行 (範例 `C:\pai\exp_yawpi2.cmd`)
  - 依序執行的鏈：範例 `/c/pai/chain5.sh`、`chain6.sh` (副本在 `notes/act/raw/rollout/`)。**一次只跑一個 Isaac Sim，且不和訓練同時跑**
  - 停掉 Windows 上的 rollout：`powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*scripts\rollout.py*" -and $_.Name -ne "powershell.exe" } | ForEach-Object { $_.ProcessId }'` 找 PID，`taskkill.exe /PID <pid> /T /F`；WSL 端的鏈用 TaskStop 或 kill
  - 一個鏈要接在另一個之後：寫一個 waiter 先 grep 前一個鏈的 log，在它的 `sleep` 空檔 kill 前一個 bash (範例 chain4/chain5 開頭)。不要直接改正在執行的 .sh (bash 逐行讀檔)
- **一律開 GUI，不要加 `--headless`** (Windows 上必定崩潰)。
- 程式碼同步 (WSL commit 後)：
  ```
  powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act'
  ```
  不要用全域 `safe.directory "*"`。正在跑的 Python 已載入程式，pull 不影響它。
- 資料搬移：Windows 錄的資料在 `/c/pai/physical-ai26-course-project/datasets/local/<name>`，訓練前 `rsync -a --exclude images` 到 WSL `datasets/local/`。
  checkpoint 反向：`rsync -a outputs/train/<job>/checkpoints/last/pretrained_model /c/pai/physical-ai26-course-project/outputs/train/<job>/`
- 常用指令：
  - 訓練：`uv run lerobot-train --dataset.repo_id=local/<ds> --dataset.root=datasets/local/<ds> --policy.type=act --policy.device=cuda --output_dir=outputs/train/<job> --job_name=<job> --steps=100000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_<job>.log 2>&1` (單獨跑約 8.5-9 steps/s，約 3.2 小時)
  - augmentation：`--dataset.image_transforms.enable=true "--dataset.image_transforms.tfs=<整個 dict 的 JSON>"` (不能逐欄覆寫；完整指令見 `raw/rollout/chain6.sh`)
  - rollout：`sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/<job>/pretrained_model --device=cuda --enable_cameras --num_envs 4 --eval_rounds=50 --seed 42 --policy_action_horizon=50 --step_hz 0` (舊版約 60-65 分鐘；commit `d67d29a` 起 policy 佇列優化 + `--step_hz 0` 約快 1.24 倍，動作與原本等價)
  - 速度拆解：rollout 加 `--profile_steps 600 --eval_rounds=1` (印出物理/渲染/觀測/policy 各段耗時後結束)
  - 錄製：`generate.py ... --num_envs 4 --record --use_lerobot_recorder --lerobot_dataset_repo_id local/<ds> --seed <n>` (4 env 約 2 分鐘/episode)；v3 加 `--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60`
  - 錄製資料檢查：`.venv/bin/python notes/act/raw/record/check_record.py datasets/local/<ds> --sheet <png>` (並目視縮圖)
  - 診斷比較：`python3 notes/act/raw/diagnose/compare_diagnose.py <a.jsonl> <b.jsonl>`
  - 逐步 trace：rollout 加 `--trace_dir=outputs/trace/<name> --trace_image_every=12` (每輪約 49 MB；8 eps 約 10 分鐘)，分析：
    `.venv/bin/python notes/act/raw/trace/analyze_trace.py --demo datasets/local/toyblocks_v1_evalcenter outputs/trace/<name> --figures <dir>` (trace 先從 Windows rsync 到 WSL `outputs/trace/`)
  - 合併資料集：`HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/<out> --operation.type merge --operation.repo_ids "['local/<a>', 'local/<b>']"` (**不要加 `--root`**，否則所有來源都讀同一路徑；已用 v0+v1 驗證過影像/動作逐一相同)
  - 資料驗證：`uv run python scripts/store.py ingest --dataset datasets/local/<ds>`；`verify --store stores/<ds> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl`；`compare ... --rollout-log <jsonl>`
  - progress 摘要 (含 missed/dropped)：`python3 notes/act/raw/rollout/progress_summary.py <jsonl>` (只能餵有 `progress` 的 log)
- Windows 環境重建：見 `notes/act/windows/` 與 experiment_log §1 (`h5py` 必須 3.14.0)。

## 4. 現有資產

| 項目 | 位置 |
|---|---|
| 資料集 v0 (50 eps) / v1 (評估中心 ±5 cm + 評估光照，47 eps，錄製 seed 1、單 env) | `datasets/local/toyblocks_v0_default`、`toyblocks_v1_evalcenter`；store 同名 |
| v2 測試 (8 eps，seed 2、4 env，不使用) / v2 正式 (錄製中) | Windows `datasets/local/toyblocks_v2_test`、`toyblocks_v2_extra` |
| checkpoint | WSL `outputs/train/{act_v0,act_v1,act_v1_aug}` (20k-100k)；Windows `outputs/train/{act_v0,act_v1,act_v1_te,act_v1_aug}/pretrained_model` |
| state machine | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` (`_PREGRASP_*` 常數、`_PREGRASP_XY_SHIFT_PER_OBJECT`)；`--sm_const` 覆寫 (`overrides.py`) |
| 診斷結果 | `notes/act/raw/diagnose/` (基準 `v1dist_seed1_x4`、v3 第一版 `v3align_seed1_x4`、修正版 `v3align2_seed1_x4`) |
| rollout 工具 | `scripts/rollout.py`：`EpisodeProgress`、`StepTrace` (`--trace_dir`)、`--profile_steps`、`--render_on_demand`/`--render_check` (未驗證) |
| trace | WSL `outputs/trace/trace_v1_{nas50,nas25,nas100,te}`；Windows `outputs/trace/trace_v1_aug_nas50` (未分析) |
| 背景鏈副本 | `notes/act/raw/rollout/chain*.sh` |
| 報告素材 | `notes/act/experiment_log.md`、`notes/act/literature.md`、`notes/act/raw/` |

## 5. 下一步 (照順序，GPU 一次一件)

1. **v2 錄製完成後** (約 11:40-12:00，chain10 同時佔用 GPU 約 1.5 小時，資料處理用 CPU 可並行)：確認 log 有 `Completed`、成功數 ≥150 → `rsync -a --exclude images` 到 WSL → `check_record.py` 檢查 + 看縮圖 → `store.py ingest` / `verify`
2. 合併 v1 + v2：`HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/toyblocks_v2_merged --operation.type merge --operation.repo_ids "['local/toyblocks_v1_evalcenter', 'local/toyblocks_v2_extra']"` (不要加 `--root`) → ingest/verify
3. 訓練 **act_v2** (fp32、100k steps、約 3.1 小時，指令同 §3) → nas50 4 env 50 eps rollout (`--step_hz 0`) + 8 eps trace；與 act_v1 (65/150) 比較成功率、missed 數、夾取偏移
4. **v3 錄製** (先問使用者要不要先看 GUI)：與 v2 相同初始條件 (`--seed 2 --num_envs 4`) 加 v3 開關，數量要讓合併後與 v2_merged 相同 (約 197 eps；v1 部分可用 `--seed 1 --num_envs 4` 補約 47 個)。每個 episode 2790 步，估計比 v2 慢約 15%。錄前幾個 episode 後先跑 `check_record.py` 看縮圖
5. 訓練 act_v3 → rollout → 比較 v1 / v2 / v3
6. 之後候選：DAgger 式修正資料、v3b (DART 式擾動)、針對性補資料、按需渲染除錯

## 6. 已知問題 / 注意事項

- **rollout 不可逐回合重現** (§7.4)；`--num_envs` 不同時初始條件序列也不同。比較設定只看成功率 + Wilson 95% CI (50 eps 約 ±13%)。nas50 三次 19/20/26 都在誤差內
- **4 env rollout 期間不能同時訓練** (VRAM 溢出，訓練掉到 0.15 steps/s，§8.2)
- 4 env rollout 每輪要等最慢的 episode；50 eps 約 60-65 分鐘
- 錄製單環境約 3 分鐘/episode (寫 PNG 是瓶頸)
- 診斷腳本：同 `--seed` 加同 `--num_envs` 才是同一組初始條件；`--sm_const` 只能覆寫 state machine 模組層級常數
- `make test` 會用 `uv run --extra dev`，會移除 decord / flash_attn，之後普通 `uv run` 會裝回來 (無害；torch 不受影響)
- `store.py compare` 會在 store 的 `findings/` 留下結果檔，測試用的 log 跑完要刪
- `pkill -f <pattern>` 會比對到自己的指令列而回傳 144，屬正常；kill 前先用 `/proc/<pid>/cmdline` 確認目標
- Windows clone 根目錄有 Isaac Sim 產生的 `ucode.elf` (untracked)。`C:\pai\` 下的 `*.log` 可刪，重要數據已在 `notes/act/raw/`
- `--render_check` 讀不到新畫面 (對照組也是 0)，在查明前不要相信它的結果；`--render_on_demand` 未驗證
- task 的 `num_rerenders_on_reset = 0`：reset 後不渲染，每輪第一次推論的影像是上一輪最後一幀 (歷來所有評估都如此)
- 診斷 `diagnose_state_machine.py` 32 eps 約 12-20 分鐘；v3 用 `--sm_const` 開啟，header 會記錄覆寫值
- bash 對 SIGTERM 要等前景 `sleep` 結束才處理；kill 鏈時連它的 `sleep` 子程序一起 kill。用 python 改寫 .sh 後要重新 `chmod +x`
