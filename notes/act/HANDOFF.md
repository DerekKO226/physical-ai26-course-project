# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材，§8 是最新的)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

最後更新：2026-12-05 17:40 UTC (系統時鐘；第 4 次對話進行中。前一版寫的 12-06 日期應為 12-05)

---

## 1. 現況

**主要結果** (rollout 一律用評估檔 `eval/toy_blocks_collection_eval.py`、`--seed 42`；細節 experiment_log §6-8)：

| 實驗 | 成功率 (50 eps) | 重點 |
|---|---|---|
| act_v0 (預設錄製分布，50 eps 資料) | 0/50 | 評估位置覆蓋 0% |
| act_v1 (依評估修正分布，47 eps)，預設 n_action_steps 100 | 5/50 | 覆蓋 100% 仍多數失敗 |
| act_v1 + temporal ensembling (te) | 17/50 (單 env)、19/50 (4 env) | |
| **act_v1 + n_action_steps 50 (nas50)** | 19/50、20/50、26/50 → **合併 65/150 = 43% (CI 36-51%)** | **目前最佳** |
| act_v1 + nas25 | 0/50、1/50 | |

**這次對話的關鍵發現** (experiment_log §8.5-8.8)：
- **失敗的根本原因是第一次夾取的定位不準**：沒進盒的方塊幾乎都是「沒被抬起」(missed)，不是掉落；逐步 trace 顯示下夾時手與方塊水平偏移，夾起的約 1-1.6 cm，夾空的 2-6 cm (state machine 示範上限約 2-3 cm)
- policy 夾空後約每 12.5 s 重試一次，偏移不變甚至變大，像照示範節奏 (每個方塊固定 810 步 = 13.5 s) 重播，而不是看畫面修正
- **抖動來自 chunk 交界** (換 chunk 時動作跳動是 chunk 內的 6-8 倍，nas25 最嚴重)；但 **te 已把抖動降到與示範相同，失敗型態卻不變** → 平滑度不是瓶頸
- 「卡在籃子上方」多數正常 (放開前停 2.3 s，示範 2.4 s)，只有偶發 14 s 懸停
- **暗光較差**：強度 2500-4333 成功 26%，其他 44-47% (§7.7)
- 文獻整理：`notes/act/literature.md` (ACT 慣例、資料量、修正示範、chunk 平滑、針對性補資料)

**正在跑**：
1. `/c/pai/chain6.sh` (log `/c/pai/chain6.log`) 在 WSL 訓練 `act_v1_aug` (只留顏色類 augmentation，brightness 0.5-1.5，§8.1)，16:54 UTC 開始，**預計約 20:05 UTC 完成**。訓練期間 GPU 不能跑 Isaac Sim (§8.2)
2. `/c/pai/chain7.sh` (log `/c/pai/chain7.log`，副本 `raw/rollout/chain7.sh`) 等 chain6 結束後依序跑：**加速量測** (fp32 vs bf16 訓練各 1500 步 `outputs/bench_train_{no,bf16}.log`；rollout `--profile_steps 600` 4 env / 1 env `/c/pai/profile_x{4,1}.log`) → act_v1_aug checkpoint rsync → nas50 4 env 50 eps rollout (`/c/pai/rollout_x4_v1_aug_nas50.log`) → 8 eps trace (`outputs/trace/trace_v1_aug_nas50`) → v3 state machine 診斷 (`outputs/diagnose/v3align_seed1_x4.jsonl`) → v2 4 env 錄製小量測試 (`datasets/local/toyblocks_v2_test`)。預計約 22:30 UTC 全部完成 (`all done`)

## 2. 背景

- 課程：NYCU Physical AI 期末專題，作業說明 `../../../docs/Course Project Spec.pdf` (repo 外)；主題是 evaluation feedback loop (收資料 → 訓練 → 評估 → 驗證找缺口 → 改進)
- 小組選 Toy Blocks；每 2 人各試一個模型，我們負責 **ACT**
- 報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 本地分支 `act`，**不推到 GitHub**；不用 HF / W&B (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)
- Commit 訊息不要加 AI co-author
- 使用者在意速度：長時間工作排成背景鏈 (`/c/pai/chain*.sh`)；隨時可能叫停，停了要確認 Windows 端 rollout 也停掉
- **使用者授權 (2026-12-05 18:45 UTC，睡前)**：自動跑到開長跑為止，不用再問。(1) v3 正式錄製：診斷 32/32 無 missed/dropped、align/descend 高度符合、錄製縮圖檢查過就可以錄，GUI 目視之後補；(2) 若量測顯示渲染是瓶頸，可自行實作「只在 policy 需要時渲染」(預設關閉的選項) 並驗證影像一致，是否主要實驗改用由使用者決定；(3) bf16 訓練驗證通過 (act_v1 bf16 成功率在 43% 的 CI 內) 後，之後訓練一律 bf16 (`ACCELERATE_MIXED_PRECISION=bf16`；lerobot 0.4.4 的 `--policy.use_amp` 對訓練無效)
- **使用者的方向 (2026-12-06)**：先專注提升「第一次就夾中」的整體成功率；夾空後補救 (DAgger 式修正) 之後再說。一次只改一個變因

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
  - rollout：`sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/<job>/pretrained_model --device=cuda --enable_cameras --num_envs 4 --eval_rounds=50 --seed 42 --policy_action_horizon=50` (約 60-65 分鐘)
  - 逐步 trace：rollout 加 `--trace_dir=outputs/trace/<name> --trace_image_every=12` (每輪約 49 MB；8 eps 約 10 分鐘)，分析：
    `.venv/bin/python notes/act/raw/trace/analyze_trace.py --demo datasets/local/toyblocks_v1_evalcenter outputs/trace/<name> --figures <dir>` (trace 先從 Windows rsync 到 WSL `outputs/trace/`)
  - 合併資料集：`HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/<out> --operation.type merge --operation.repo_ids "['local/<a>', 'local/<b>']"` (**不要加 `--root`**，否則所有來源都讀同一路徑；已用 v0+v1 驗證過影像/動作逐一相同)
  - 資料驗證：`uv run python scripts/store.py ingest --dataset datasets/local/<ds>`；`verify --store stores/<ds> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl`；`compare ... --rollout-log <jsonl>`
  - progress 摘要 (含 missed/dropped)：`python3 notes/act/raw/rollout/progress_summary.py <jsonl>` (只能餵有 `progress` 的 log)
- Windows 環境重建：見 `notes/act/windows/` 與 experiment_log §1 (`h5py` 必須 3.14.0)。

## 4. 現有資產

| 項目 | 位置 |
|---|---|
| 資料集 v0 (50 eps) / v1 (評估中心 ±5 cm + 評估光照，47 eps，錄製 seed 1) | `datasets/local/toyblocks_v0_default`、`toyblocks_v1_evalcenter`；store 同名 |
| checkpoint | WSL `outputs/train/act_v0`、`act_v1` (20k-100k)；Windows `outputs/train/{act_v0,act_v1,act_v1_te}/pretrained_model` (`act_v1_te` = 改 config.json 開 temporal ensembling) |
| 驗證 spec | `my_specs/object_pose.ttl` (評估中心 ±3 cm)、`my_specs/image_augmentation.ttl` |
| rollout 工具 | `scripts/rollout.py`：`EpisodeProgress` (`progress` 欄位，含 `lift_m`，commit `28b2cca`/`41ed2d0`)、`StepTrace` (`--trace_dir`，commit `e566f1b`)。成功判定與評估檔未改 |
| trace 資料 | WSL `outputs/trace/trace_v1_{nas50,nas25,nas100,te}` (各 8 eps，同初始條件，不在 git)；分析輸出與代表圖 `notes/act/raw/trace/` |
| 報告素材 | `notes/act/experiment_log.md`、`notes/act/literature.md`、`notes/act/raw/` |

## 5. 下一步 (使用者已同意的順序)

**步驟 0：評估 act_v1_aug** (chain6.log 出現 `all done` 後)
- `rsync` checkpoint 到 Windows → nas50、4 env、50 eps rollout (可順便加 8 eps trace)
- 寫進 experiment_log §8 新的一節：與 act_v1 nas50 合併結果 (65/150) 比較，**特別看暗光段 (強度 2500-4333) 成功率** (act_v1 是 26%)

**方法 2：改善 state machine 示範的對準方式 → 資料 v3 (程式已完成，commit `cf641e4`、`61861fb`，等 sim 驗證)**
- 使用者決定 (第 4 次對話)：低處停留約 6 cm、停 60 步、慢降；v3 不加 DART 式擾動 (之後另做 v3b)；保留 yaw jitter
- 實作：`_PREGRASP_ALIGN_STEPS` / `_PREGRASP_DESCENT_STEPS` > 0 時啟用 (預設 0 = v0-v2 行為，已離線確認時間軸相同)。approach 停在手 (panda_hand) 高於方塊 0.17 m (手夾取時約停在 +0.11 m，所以約高 6 cm)，停 60 步，再以 1 mm/step 下降 60 步 (原本峰值約 3.5 mm/step)，接原本的 grasp 階段。每方塊 810 → 930 步
- 錄製/診斷開啟方式：`--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60` (`generate.py` 與 `diagnose_state_machine.py` 都支援)
- 診斷新增 `hand_minus_obj_align` (align 結束時手與方塊偏移)；`hand_minus_obj_approach` 在 v3 是 descend 結束時。對照基準 `outputs/diagnose/v1dist_seed1_x4.jsonl` (32/32，同 seed/num_envs)
- 動機 (§8.9)：示範在方塊上方 30 cm 對準後 100 步直接下降、30 步就夾，手腕相機從高處看方塊很小
- 驗證 (chain7 會跑)：確認成功率仍 100%、夾取偏移不變大、align 結束時手高約 +0.17 m、descend 結束時已到夾取高度。**也要開 GUI 目視一次**動作是否自然
- v3 錄製量與 v2 合併後相同 (約 197 eps) 以公平比較

**方法 1：v2 多錄 150 eps (舊 state machine)**
- 新資料集 `toyblocks_v2_extra`，`--seed 2` (v1 用 seed 1，同 seed 會重複初始條件)，維持 ±5 cm (錄製設定已在 env cfg，commit `61d47df`)
- 先測多 env 錄製小量：`sim.cmd scripts\datagen\generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_demos 8 --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id local/toyblocks_v2_test --seed 2` (不加 headless)，
  `store.py ingest` 後確認 episode 數與影像正確，再正式錄 (`--num_demos` 算嘗試次數，只存成功的，設約 160 以得到 ≥150)
- 錄完：rsync → 與 v1 合併 (`toyblocks_v2_merged`) → ingest/verify → 訓練 `act_v2` → nas50 rollout + trace，比較夾取偏移與成功率

**GPU 排程建議** (一次一件事)：act_v1_aug 訓練 (到約 20:05) → act_v1_aug rollout (1 h) → v2 多 env 小量測試 → v2 正式錄製 → 訓練 act_v2 (3.2 h，期間可寫程式/分析) → act_v2 rollout；方法 2 的 state machine 診斷插在 Isaac Sim 空檔

### 其他候選 (未排程)
- **DAgger 式修正資料** (使用者認可但排後面)：policy 跑 rollout，偵測到偏離 (例如下降時偏 >1.5 cm 或夾空) 時由 state machine 從當下狀態接手，只記錄接手片段。可在「夾之前」介入以提高一次成功率。需確認 state machine 能否從任意中間狀態接手
- 針對性補資料 (Mulligan)：bridge 在評估中心 x-/y+ 象限成功率 32% (8/25) vs 其他 54-65%，證據弱
- 中間 checkpoint (60k/80k) 成功率；nas 在 50 附近細掃 (35/40/75)；訓練開 AMP (使用者先前沒選)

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
