# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材，§11 是最新的)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

**時間一律用臺灣時間 (UTC+8) 報給使用者**；log 裡的時間戳多半是 UTC (`date -u`)，回報時要換算。
最後更新：2026-12-10 臺灣時間 (第 10 次對話結束時)

---

## 1. 現況

**時程**：12-10 組內 meeting **已結束**，但**本對話沒有得知 meeting 的決定**：新對話開始時先問使用者組上選了什麼方向、ACT 接下來要做什麼。報告截止 12-22 (英文 PDF，15 頁內)。

**目前最佳：act_v6 (v6 示範 198 eps，200k) + te (k 0.01) = 200/200**，評估 seed 42 / 0 / 123 / 2026 各 50 eps，200 個初始條件互不相同，CI [98.1%, 100%]；act_v4 te 同樣 4 個 seed 167/200 (p = 5.5e-11) (experiment_log §10.20-10.22)。act_v6 nas50 (seed 42) 43/50。
- v6 = v4short + green 夾取目標 -x 0.6 cm (`_GRASP_XY_OFFSET_PER_OBJECT` green (-0.011, -0.01))，來自容忍度測試 (§10.18-10.19)
- **評估設定 (§10.23)**：已合併課程修正 `99327bf` (`rollout.py` reset 後重新渲染 5 次，預設值)；之前的結果都是 rerender 0。act_v6 te 在 rerender 5 下 seed 42、0 都是 50/50 (與 rerender 0 相同)
- **課程 repo 同步**：已加 remote `upstream` (HCIS-Lab 原始 repo)，`git fetch upstream` 看助教新 commit；組上 fork (`origin`，DerekKO226) 的 main 還沒同步 `99327bf`，已建議在 meeting 提出
- **注意 (§10.21)**：同一個評估 seed 重跑，初始條件大多相同 (46/50)，兩輪不可合併當獨立樣本；要新情境就換 seed
- act_v6 100k + te 評估 (chain29) 跑到 12 eps (9/12) 時 Isaac Sim 無錯誤訊息結束，原因不明，未重跑

**第 10 次對話 (12-10) 做了什麼** (細節 experiment_log §11)：
- 回答組員/使用者問題並記錄：評估情境與訓練示範沒有重疊 (分布內、未見過的組合)、示範只有 15/198 三方塊都在評估範圍內、FPS 一致 (都 60 Hz)、rollout 同步所以推論慢不影響、ACT 51.6M 參數 (推論 34.2M)。分析腳本 `notes/act/raw/analysis/{overlap,coverage}.py`
- 推到組上 fork 的 **`ACT-Eric`** 分支，根目錄 `README.md` 改成給組員看的英文總結 (使用者要求刪掉「Not done yet」一節，不要加回)
- **模型權重還沒上傳**：207 MB 超過 GitHub 100 MB 上限。建議 GitHub Release (tag 例如 `act-v6`，只放 `pretrained_model` + te 版 config)，**等使用者決定**，上傳後把連結補進 README

**之前的 meeting 材料** (已用過)：進度報告 `notes/act/progress_1210/progress_report.md` (轉 PDF：`cd` 到 scratch 目錄後 `uv run --no-project --with markdown python notes/act/progress_1210/md2html.py <md> /c/pai/report/progress_report.html`，再用 Windows Chrome `--headless=new --print-to-pdf`，需 `--user-data-dir` 指到暫存目錄)、示範影片 `act_v6_te_seed42_ep001.mp4`；錄影功能 `rollout.py --video_dir=<dir> [--video_every 2]`

**沒有正在跑的工作，GPU 閒置。**

**下一步**：先問使用者 meeting 的決定。候選：期末報告撰寫 (README 和 experiment_log 開頭的「報告章節對照」可當骨架)、權重上傳 (GitHub Release)、分布外測試 (更大位置範圍、光照)、act_v6 100k 重跑 (訓練長度)、nas50 剩下的失敗

## 2. 背景與使用者偏好

- 課程：NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；主題是 evaluation feedback loop。小組選 Toy Blocks，我們負責 **ACT**。報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 本地分支 `act`，使用者 12-10 要求推到組上 fork 的 **`ACT-Eric`** 分支 (`git push origin act:ACT-Eric`；只在使用者要求時推；不 merge 進 main)。分支根目錄 `README.md` 是給組員看的英文 ACT 總結 (課程原本的改名為 `COURSE_README.md`)，結果或做法有重大變動時要同步更新；不用 HF / W&B (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)；commit 不加 AI co-author
- 使用者睡覺或離開時會授權全自動繼續 (先回答待決問題，之後不用問)
- 使用者在意速度：長工作排成背景鏈 (`/c/pai/chain*.sh`)，GPU 不要閒著；不再提供資訊的實驗可以停
- 方向：先提升「第一次就夾中」；夾空後補救 (DAgger 式修正) 之後再說。**一次只改一個變因**
- 使用者會看示範的腕部畫面來判斷設計是否合理 (12-06 晚上因此停掉 v3)；新的示範設計先做診斷 + 小量測試錄製，把關鍵畫面給使用者看再正式錄製
- 已決定：按需渲染擱置 (§9.12)；**評估改用課程預設 rerender 5** (12-09 合併 `99327bf`，§10.23)；給助教的訊息 (舊畫面問題) 已被課程修正取代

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
- **背景鏈一律用 `setsid nohup /bin/bash /c/pai/chainX.sh > /c/pai/chainX.log 2>&1 < /dev/null &` 啟動**：用 `run_in_background` 啟動的鏈會在該對話結束時一起被終止 (chain25b 12:39 因此中斷，GPU 閒置 1 小時)。啟動後另掛 waiter (`until grep -q "all done" <log>; do sleep 60; done`，run_in_background) 收完成通知；新對話同樣用 waiter 等
- 50 eps 的設定比較：p 值用 Fisher 雙尾 (WSL 系統 python 沒有 scipy，用 `math.comb` 手算，見 §10.10)
- 訓練 196 eps (2425 幀) 100k steps 約 3.8 小時 (9.3 → 實際平均約 7.2 steps/s，比 47 eps 慢)
- `check_record.py --sheet` 產生的 PNG 很大 (v2 13 MB)，存進 notes 前先縮成 JPG (範例 `raw/record/v2_extra_sheet.jpg`)
