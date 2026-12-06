# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材，§10 是最新的)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

**時間一律用臺灣時間 (UTC+8) 報給使用者**；log 裡的時間戳多半是 UTC (`date -u`)，回報時要換算。
最後更新：2026-12-06 22:50 臺灣時間 (第 6 次對話結束時)

---

## 1. 現況

**正在跑** (第 6 次對話用 run_in_background 啟動；新對話**不會收到通知**，要自己看 log)：
- `/c/pai/chain16.sh` (log `/c/pai/chain16.log`，20:10 開始) = **v3b 正式錄製**：`toyblocks_v3b_extra` (seed 2、4 env、152 次，log `/c/pai/gen_v3b_extra.log`，預計 12-07 約 02:20 結束) → `toyblocks_v3b_base` (seed 1、48 次，`gen_v3b_base.log`，約 04:20 結束)
- `/c/pai/chain17.sh` (log `/c/pai/chain17.log`) 等 chain16 結束後自動執行：rsync → `check_record` → 合併 `toyblocks_v3b_merged` (base 在前) → 抽查 → 訓練 **act_v3b** (約 08:20 結束，log `outputs/train_act_v3b.log`) + 同時 ingest/verify (`outputs/store_v3b_*.log`) → 複製 checkpoint → nas50 50 eps (`/c/pai/act_v3b_nas50.log`) + 8 eps trace (`trace_v3b_nas50`) → 約 **12-07 09:00** 出現 `all done`。任何檢查失敗都會印出原因並停止
- 22:46 檢查：v3b_extra 64/152 (1 次失敗，第 51 次；失敗的自動丟棄)，約 2.4 分鐘/次，時程照預估；chain17 在等 chain16 (pid 1181652)
- 進度：`grep -a "success\.\|fail\." /c/pai/gen_v3b_extra.log | tail -1`；活著：`pgrep -af "chain1[67].sh"`；waiter：`until grep -q "all done" /c/pai/chain17.log; do sleep 60; done`

**v3 已停** (使用者決定，experiment_log §10.1)：v3 的閉合位置刻意和 v2 相同，示範裡方塊一直在正中間，教不了修正。改做 **v3b = v3 + DART 式擾動**：approach 目標隨機偏 0-3 cm，align 前 30 步修回 (§10.2-10.4)。診斷 32/32、測試錄製 8/8，使用者看過腕部畫面 `raw/record/v3b_test_wrist_correction.jpg` 後同意正式錄製並全自動進行。Windows 上的 `toyblocks_v3_extra` (16 eps 半成品) 不使用

**主要結果** (rollout 一律用評估檔、`--seed 42`、每步渲染、rerender 0；細節 experiment_log §6-9)：

| 實驗 | 成功率 (50 eps) | 重點 |
|---|---|---|
| act_v0 (預設錄製分布) | 0/50 | 評估位置覆蓋 0% |
| act_v1 (依評估修正分布，47 eps)，n_action_steps 100 | 5/50 | |
| act_v1 + temporal ensembling | 17/50、19/50 | 抖動消失但失敗型態不變 |
| **act_v1 + nas50** | 19/50、20/50、26/50 → **65/150 = 43%** | **目前最佳** |
| act_v1 + nas25 | 0/50、1/50 | |
| act_v1_aug (顏色 augmentation) + nas50 | 23/50 | 沒幫助 (§9.3、9.9) |
| act_v1 nas50 + 按需渲染 N=3 | 12/50 | **顯著變差** (p≈0.01)，按需渲染擱置 (§9.11、9.12) |
| act_v1 nas50 + rerender 3 | 20/50 | 修掉舊畫面，成功率不變 (§9.14) |
| **act_v2** (v1+v2 196 eps，100k = 1.68 epoch) + nas50 | **3/50** | 閉合太早 (照示範時機)，示範閉合高度對定位誤差容忍度低 (§9.15) |
| act_v1 20k checkpoint (1.4 epoch) | 0/50 | 定位差 5 cm、抖動大，和 act_v2 的失敗不同 (§9.17) |

**已知的失敗原因** (§8.5-8.8、9.9)：第一次夾取定位不準 (夾空的手偏 2-6 cm)，夾空後照示範節奏重試、不修正。少見：在方塊上方懸停卡住 (aug ep07，11-19 s)。

第 5 次對話的細節見 experiment_log §9.8-9.17 (reset 舊畫面與 rerender、按需渲染擱置、act_v2 分析、act_v1 20k)。

## 2. 背景與使用者偏好

- 課程：NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；主題是 evaluation feedback loop。小組選 Toy Blocks，我們負責 **ACT**。報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 本地分支 `act`，**不推到 GitHub**；不用 HF / W&B (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)；commit 不加 AI co-author
- 使用者睡覺或離開時會授權全自動繼續 (先回答待決問題，之後不用問)
- 使用者在意速度：長工作排成背景鏈 (`/c/pai/chain*.sh`)，GPU 不要閒著；不再提供資訊的實驗可以停
- 方向：先提升「第一次就夾中」；夾空後補救 (DAgger 式修正) 之後再說。**一次只改一個變因**
- 使用者會看示範的腕部畫面來判斷設計是否合理 (12-06 晚上因此停掉 v3)；新的示範設計先做診斷 + 小量測試錄製，把關鍵畫面給使用者看再正式錄製
- 已決定：按需渲染擱置 (§9.12)；rerender 當實驗，主要評估維持 0；給助教的訊息等使用者告知隊友後自己決定送不送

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
| v2 (seed 2、4 env，149 eps) / 合併 v1+v2 (196 eps) | WSL `datasets/local/toyblocks_v2_extra`、`toyblocks_v2_merged`；store 同名。v2_test (8 eps，不使用) 只在 Windows |
| v3 測試 (8 eps) / v3b 測試 (8 eps，v3 開關 + `_PREGRASP_PERTURB_MAX_M=0.03`) | WSL `datasets/local/toyblocks_v3_test`、`toyblocks_v3b_test`；Windows `toyblocks_v3_extra` 是中止的半成品 |
| v3b 正式 (錄製中) | Windows → chain17 複製到 WSL `toyblocks_v3b_extra`、`toyblocks_v3b_base`、合併 `toyblocks_v3b_merged` |
| checkpoint | WSL `outputs/train/{act_v0,act_v1,act_v1_aug,act_v2}` (20k-100k)；Windows `outputs/train/{act_v0,act_v1,act_v1_te,act_v1_aug,act_v2,act_v1_020k}/pretrained_model` |
| state machine | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` (`_PREGRASP_*` 常數、`_PREGRASP_XY_SHIFT_PER_OBJECT`、v3b 擾動 `_PREGRASP_PERTURB_*`)；`--sm_const` 覆寫 (`overrides.py`) |
| 診斷結果 | `notes/act/raw/diagnose/` (基準 `v1dist_seed1_x4`、v3 第一版 `v3align_seed1_x4`、修正版 `v3align2_seed1_x4`、v3b `v3b_seed1_x4`)；容忍度測試產生器 `make_tolerance_cmds.py` |
| rollout 工具 | `scripts/rollout.py`：`EpisodeProgress`、`StepTrace` (`--trace_dir`)、`--profile_steps`、`--render_check` (`--render_check_round_start`)、`--rerender_on_reset`、`--render_on_demand` (不等價，勿用) |
| trace | WSL `outputs/trace/trace_v1_{nas50,nas25,nas100,te,aug_nas50,020k_nas50}`、`trace_v2_nas50` (分析結果 `notes/act/raw/trace/analysis_*.txt`) |
| 背景鏈副本 | `notes/act/raw/rollout/chain*.sh` |
| 報告素材 | `notes/act/experiment_log.md`、`notes/act/literature.md`、`notes/act/raw/`；給助教的訊息草稿 `notes/act/ta_message_draft.md` |

## 5. 下一步 (照順序，GPU 一次一件)

1. **chain17 結束後** (約 12-07 09:00)：看 `chain17.log` (成功數、合併集數應約 196-200、抽查 ok、`Final success`)；錄製資料縮圖 `check_record.py --sheet` 目視 (PNG 縮成 JPG 再存 notes)；store verify 結果 (`outputs/store_v3b_*.log`)
2. 分析 act_v3b：trace rsync 到 WSL 後用 `analyze_trace.py` (`--demo datasets/local/toyblocks_v3b_merged`)，和 act_v2 (3/50)、act_v1 (65/150) 比較。重點：第一次閉合前有沒有在上方停下來修正 xy、閉合時 xy 偏移和手高、blue 是否變差、懸停卡住。結果寫進 experiment_log §10
3. 候選 (依結果選)：
   - act_v3b 有改善 → 擾動大小/修正段長度調整、也在 descend 加擾動、更多資料
   - 沒改善 → 先看 policy 有沒有學到停留 (是否還是提早下降)；**夾取容忍度測試** (`C:\pai\tol\*.cmd`，§9.17，約 2.4 小時)；訓練更久 (300k)；更低更深的夾取；DAgger 式修正
   - 角度 (yaw) 對不準也可能是因素 (使用者看圖時提到，方塊相對夾爪轉 15-20 度)，目前未處理

## 6. 已知問題 / 注意事項

- **rollout 不可逐回合重現** (§7.4)；`--num_envs` 不同時初始條件序列也不同。比較設定只看成功率 + Wilson 95% CI (50 eps 約 ±13%)。nas50 三次 19/20/26 都在誤差內
- **4 env rollout 期間不能同時訓練** (VRAM 溢出，訓練掉到 0.15 steps/s，§8.2)
- 4 env rollout 每輪要等最慢的 episode；50 eps 約 27-30 分鐘 (每步渲染、`--step_hz 0`)
- 錄製單環境約 3 分鐘/episode (寫 PNG 是瓶頸)
- 診斷腳本：同 `--seed` 加同 `--num_envs` 才是同一組初始條件；`--sm_const` 只能覆寫 state machine 模組層級常數
- `make test` 會用 `uv run --extra dev`，會移除 decord / flash_attn，之後普通 `uv run` 會裝回來 (無害；torch 不受影響)
- `store.py compare` 會在 store 的 `findings/` 留下結果檔，測試用的 log 跑完要刪
- `pkill -f <pattern>` 會比對到自己的指令列而回傳 144，屬正常；kill 前先用 `/proc/<pid>/cmdline` 確認目標
- Windows clone 根目錄有 Isaac Sim 產生的 `ucode.elf` (untracked)。`C:\pai\` 下的 `*.log` 可刪，重要數據已在 `notes/act/raw/`
- `--render_on_demand` 會改變影像與 policy 行為 (§9.11-9.12)，不要用於評估；`--render_check` 已修正 (commit `5c16fe9`)
- task 的 `num_rerenders_on_reset = 0`：每輪第一次推論的影像是上一輪最後一幀 (歷來所有評估都如此，主要評估維持)；`--rerender_on_reset 3` 可修 (§9.13)
- 診斷 `diagnose_state_machine.py` 32 eps 約 12-20 分鐘；v3 用 `--sm_const` 開啟，header 會記錄覆寫值
- bash 對 SIGTERM 要等前景 `sleep` 結束才處理；kill 鏈時連它的 `sleep` 子程序一起 kill。用 python 改寫 .sh 後要重新 `chmod +x`
- 訓練 196 eps (2425 幀) 100k steps 約 3.8 小時 (9.3 → 實際平均約 7.2 steps/s，比 47 eps 慢)
- `check_record.py --sheet` 產生的 PNG 很大 (v2 13 MB)，存進 notes 前先縮成 JPG (範例 `raw/record/v2_extra_sheet.jpg`)
