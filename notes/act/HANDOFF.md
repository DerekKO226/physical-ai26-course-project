# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材，§10 是最新的)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

**時間一律用臺灣時間 (UTC+8) 報給使用者**；log 裡的時間戳多半是 UTC (`date -u`)，回報時要換算。
最後更新：2026-12-08 12:40 臺灣時間 (第 8 次對話結束時)

---

## 1. 現況

**時程**：**12-10 要向組員報告進度**，組內再決定方向 → 12-10 前把 ACT 做到最好 (使用者 12-08 10:15)。報告截止仍是 12-22。

**目前最佳：act_v4 (v4short 示範 197 eps，200k) + te (k 0.01) = 40/50 (80%)**，CI [67%, 89%]；vs act_v3b_200k te 30/50 p = 0.049、vs act_v1 nas50 43% p < 0.0001 (experiment_log §10.17)。act_v4 nas50 32/50、nas100 10/50 (nas100 不適合快的 v4 示範)。
- v4 解決了卡住 (trace 0 段) 與 blue (閉合後 9.1-10 cm)。**剩下的瓶頸是 green**：te 的 10 次失敗全是 green 先失敗 (第一次夾中約 78%)；v4 green 在約 10 cm 閉合，xy 1.0-1.1 cm 就夾空；v3b 在 11-13.5 cm 閉合，xy 1.4 cm 仍抬起
- 夾空後：te 幾乎不會成功重試；nas50 會 (green 13 次重夾成功)

**正在跑：chain25 容忍度測試剩下 8 組 (12:30 起，約 45 分鐘，log `/c/pai/chain25b.log`)**，由上一個對話啟動 → 新對話用 waiter 等：`until grep -q "all done" /c/pai/chain25b.log; do sleep 60; done` (run_in_background)。設計與第一組結果見 experiment_log §10.18 (v4、green +x 1.2 cm：8/16 抬起)。
完成後：
1. 複製結果：`for t in $(cat /c/pai/tol5/order.txt); do cp /c/pai/physical-ai26-course-project/outputs/diagnose/$t.jsonl notes/act/raw/diagnose/; done`；每組算 green 抬起數 (jsonl 的 `objects.green_block.lifted`)，v4 vs v5 比較；`compare_diagnose.py v4short_seed1_x4.jsonl v5_seed1_x4.jsonl` 確認 v5 不偏移時 32/32、green 閉合高度回到約 11 cm、blue/red 與 v4 相同、沒有新的靜止段。寫 §10.18 結果
2. 若 v5 明顯更耐誤差：跑 v5 測試錄製 `cmd.exe /c "C:\pai\gen_v5_test.cmd"` (8 eps，約 15 分鐘) → rsync + `check_record.py` + `demo_holds.py toyblocks_v5_test` + green 腕部畫面 (`raw/record/wrist_frames.py`，green 約 f270-f420) **給使用者看**
3. 使用者同意後啟動 **`/c/pai/chain26.sh`** (已寫好、未啟動；副本 `raw/rollout/chain26.sh`)：錄製 v5_extra/base (約 5.5 h) → 合併 → 訓練 act_v5 200k (約 6 h) → te、nas50 50 eps + trace → act_v5 te、act_v4 te 各再 50 eps (報告用 CI)。12-08 下午開始的話 12-09 清晨完成
4. 12-09：分析 act_v5，整理給組員的進度材料 (各版本成功率表、失敗機制、示範設計的演進)

**第 8 次對話的主要結論** (experiment_log §10.14-10.17)：
- §10.14：失敗幾乎都是「沒夾起來」；v3b 的 blue 失敗與卡住都來自示範設計 (下降只到 11.7 cm 就閉合、示範中的靜止段)
- §10.15-10.16：v4 (v4short) = align 30、descent 70、approach 60、hover 190、move_above_box 200
- §10.17：act_v4 結果 (上面)
- 「夾空後重抓」示範：決定等 green 修正後再看第一次夾中率 (v4 episode 37.9 s，離 60 s 有 22 s 餘裕)
- 統計：50 eps CI 約 ±13%；8 eps 只看機制指標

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
  - 錄製：`generate.py ... --num_envs 4 --record --use_lerobot_recorder --lerobot_dataset_repo_id local/<ds> --seed <n>` (4 env 約 2 分鐘/episode)；v3 加 `--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60`；**v4**：`--sm_const _PREGRASP_ALIGN_STEPS=30 --sm_const _PREGRASP_DESCENT_STEPS=70 --sm_const _PREGRASP_PERTURB_MAX_M=0.03 --sm_const _PHASE_DURATIONS_PER_OBJECT=(190,60,30,100,200,50,30)` (含括號，寫進 `.cmd` 檔，範例 `C:\pai\gen_v4_extra.cmd`)
  - 錄製資料檢查：`.venv/bin/python notes/act/raw/record/check_record.py datasets/local/<ds> --sheet <png>` (並目視縮圖)
  - 診斷比較：`python3 notes/act/raw/diagnose/compare_diagnose.py <a.jsonl> <b.jsonl>` (含閉合結束手高、閉合前靜止步數；示範靜止段用 `raw/trace/demo_holds.py <ds 名稱>`)
  - 失敗拆解 (合併多個 rollout log)：`python3 notes/act/raw/rollout/failure_breakdown.py <jsonl...>`
  - 逐步 trace：rollout 加 `--trace_dir=outputs/trace/<name> --trace_image_every=12` (每輪約 49 MB；8 eps 約 10 分鐘)，分析：
    `.venv/bin/python notes/act/raw/trace/analyze_trace.py --demo datasets/local/toyblocks_v1_evalcenter outputs/trace/<name> --figures <dir>` (trace 先從 Windows rsync 到 WSL `outputs/trace/`)
  - 合併資料集：`HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/<out> --operation.type merge --operation.repo_ids "['local/<a>', 'local/<b>']"` (**不要加 `--root`**，否則所有來源都讀同一路徑；已用 v0+v1 驗證過影像/動作逐一相同)
  - 資料驗證：`uv run python scripts/store.py ingest --dataset datasets/local/<ds>`；`verify --store stores/<ds> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl`；`compare ... --rollout-log <jsonl>`
  - progress 摘要 (含 missed/dropped)：`python3 notes/act/raw/rollout/progress_summary.py <jsonl>` (只能餵有 `progress` 的 log)
  - temporal ensembling：複製 `pretrained_model`，config.json 改 `temporal_ensemble_coeff` (k；LeRobot wᵢ = exp(-k·i)，i=0 最舊) 與 `n_action_steps=1`，rollout **不加** `--policy_action_horizon` (範例 `raw/rollout/chain20b.sh` 的 `mkte`)。4 env 50 eps 約 57-66 分鐘；nas100 加 `--policy_action_horizon=100`
  - 續訓 (ACT 固定 LR，續訓 = 訓練更久)：`uv run lerobot-train --config_path=outputs/train/<job>/checkpoints/<step>/pretrained_model/train_config.json --resume=true --steps=<新總步數>`，寫回同一目錄 (已驗證，§10.5)。v3b 199 eps 約 8.2-9.4 steps/s，100k 步約 3-3.4 小時
  - trace 細部分析 (`notes/act/raw/trace/`)：`stalls.py <traces>` (卡住段：3 s 內移動 < 1.5 cm)、`grasp_detail.py <traces> --block blue_block` (每次閉合的手高/xy/下降速度/是否抬起)、`phase_positions.py <trace>` (每 2 s 手與方塊位置)、`demo_holds.py <datasets>` (示範靜止段長度)
- Windows 環境重建：見 `notes/act/windows/` 與 experiment_log §1 (`h5py` 必須 3.14.0)。

## 4. 現有資產

| 項目 | 位置 |
|---|---|
| 資料集 v0 (50 eps) / v1 (評估中心 ±5 cm + 評估光照，47 eps，錄製 seed 1、單 env) | `datasets/local/toyblocks_v0_default`、`toyblocks_v1_evalcenter`；store 同名 |
| v2 (seed 2、4 env，149 eps) / 合併 v1+v2 (196 eps) | WSL `datasets/local/toyblocks_v2_extra`、`toyblocks_v2_merged`；store 同名。v2_test (8 eps，不使用) 只在 Windows |
| v3 測試 (8 eps) / v3b 測試 (8 eps，v3 開關 + `_PREGRASP_PERTURB_MAX_M=0.03`) | WSL `datasets/local/toyblocks_v3_test`、`toyblocks_v3b_test`；Windows `toyblocks_v3_extra` 是中止的半成品 |
| v4 測試 (8 eps，v4 2605 幀) / v4short 測試 (8 eps，2275 幀，正式錄製用這個設定) | WSL `datasets/local/toyblocks_v4_test`、`toyblocks_v4short_test`；腕部畫面 `raw/record/v4_test_wrist_{green,blue}.jpg`；正式版 `toyblocks_v4_{extra,base,merged}` 由 chain24 產生 |
| v4 正式 (150 + 47) / 合併 197 eps | WSL `datasets/local/toyblocks_v4_{extra,base,merged}`；store 同名 (base/extra)；checkpoint WSL `outputs/train/act_v4` (20k-200k)、Windows `act_v4` (200k)、`act_v4_100k`、`act_v4_te`；trace `trace_v4_{te,nas50}`；green/blue/red 閉合 `raw/trace/grasp_*_v4.txt` |
| v3b 正式 (151 + 48) / 合併 199 eps | WSL `datasets/local/toyblocks_v3b_extra`、`toyblocks_v3b_base`、`toyblocks_v3b_merged`；store 同名 (base/extra) |
| checkpoint | WSL `outputs/train/{act_v0,act_v1,act_v1_aug,act_v2}` (20k-100k)、`act_v3b` (20k-200k，200k 有 training_state)；Windows `outputs/train/{act_v0,act_v1,act_v1_te,act_v1_aug,act_v2,act_v1_020k,act_v3b,act_v3b_te,act_v3b_200k,act_v3b_200k_te,act_v3b_200k_te0,act_v3b_200k_tem01,act_v3b_200k_tem03}/pretrained_model` |
| state machine | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` (`_PREGRASP_*` 常數、`_PREGRASP_XY_SHIFT_PER_OBJECT`、v3b 擾動 `_PREGRASP_PERTURB_*`)；`--sm_const` 覆寫 (`overrides.py`) |
| 診斷結果 | `notes/act/raw/diagnose/` (基準 `v1dist_seed1_x4`、v3 第一版 `v3align_seed1_x4`、修正版 `v3align2_seed1_x4`、v3b `v3b_seed1_x4`)；容忍度測試產生器 `make_tolerance_cmds.py` |
| rollout 工具 | `scripts/rollout.py`：`EpisodeProgress`、`StepTrace` (`--trace_dir`)、`--profile_steps`、`--render_check` (`--render_check_round_start`)、`--rerender_on_reset`、`--render_on_demand` (不等價，勿用) |
| trace | WSL `outputs/trace/trace_v1_{nas50,nas25,nas100,te,aug_nas50,020k_nas50}`、`trace_v2_nas50`、`trace_v3b_{nas50,te,nas100,200k_nas50,200k_te,200k_te0,200k_tem01,200k_tem03}` (分析結果 `notes/act/raw/trace/analysis_*.txt`；卡住統計 `stalls.py` → `stalls_all.txt`；示範靜止段 `demo_holds.py`) |
| 背景鏈副本 | `notes/act/raw/rollout/chain*.sh` |
| 報告素材 | `notes/act/experiment_log.md`、`notes/act/literature.md`、`notes/act/raw/`；給助教的訊息草稿 `notes/act/ta_message_draft.md` |

## 5. 下一步

見 §1 的 1-4。之後的候選 (依 act_v5 結果與 12-10 組內討論)：重試示範、te 係數、報告撰寫。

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
- 鏈裡的 `(cd /c/pai && cmd.exe ...)` 子 shell 和主程序**指令列相同** (`/bin/bash /c/pai/chainX.sh`)；只想在某步之後停鏈時，用 `ps -o ppid=` 找主 PID，等該步結束後只 kill 主 PID 和它的 `sleep` (範例：本次停 chain20b)，不要 `pkill -f` 整批 (會殺掉正在跑的 rollout 子 shell)
- **bash `while read` 迴圈裡呼叫 `cmd.exe` 要加 `< /dev/null`**，否則 cmd.exe 會讀走迴圈的 stdin，只跑一輪就結束 (chain25)
- `--sm_const` 的 dict / tuple 值：寫進 `.cmd` 檔，dict 用雙引號包住 (範例 `C:\pai\tol5\*.cmd`、`C:\pai\gen_v5_test.cmd`)
- 背景鏈是哪個對話啟動的，就只有那個對話會收到完成通知；新對話要用 `until grep -q ... ; do sleep 60; done` 之類的 waiter (run_in_background) 等 log
- 50 eps 的設定比較：p 值用 Fisher 雙尾 (WSL 系統 python 沒有 scipy，用 `math.comb` 手算，見 §10.10)
- 訓練 196 eps (2425 幀) 100k steps 約 3.8 小時 (9.3 → 實際平均約 7.2 steps/s，比 47 eps 慢)
- `check_record.py --sheet` 產生的 PNG 很大 (v2 13 MB)，存進 notes 前先縮成 JPG (範例 `raw/record/v2_extra_sheet.jpg`)
