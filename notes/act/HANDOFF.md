# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

最後更新：2026-12-05 14:20 UTC (第 3 次對話進行中)

---

## 1. 現況

**主要結果** (細節 experiment_log.md §6-7；所有 rollout 都是評估檔 `eval/toy_blocks_collection_eval.py`、`--seed 42`、50 episodes)：

| 實驗 | 成功率 | 重點 |
|---|---|---|
| act_v0 (預設錄製分布，50 eps) | 0/50 | 資料驗證在訓練前就顯示評估位置覆蓋 0% |
| act_v1 (依評估修正分布，47 eps)，預設推論 n_action_steps 100 | 5/50 (10%) | 覆蓋 100% 但仍多數失敗 → 能力問題 |
| act_v1 + temporal ensembling | 17/50 (34%) | |
| act_v1 + n_action_steps 50 | 19/50 (38%)；4 env 重跑 20/50 (40%) | **目前最佳設定** |
| act_v1 + n_action_steps 25 / 10 | 0/50 / 0/14 (停掉) | 原因未知 (「停頓」假設已被推翻，§7.5) |

**關鍵發現**：
- 重新規劃頻率是最大改善來源 (10% → 38%)；但太頻繁 (≤25) 完全失敗
- rollout **不可逐回合重現** (同設定重跑只有 5/10 一致，§7.4) → 只看成功率與信賴區間 (50 eps 的標準誤約 ±7%)
- **瓶頸是綠色 bridge**：nas50 的 30 個失敗中 23 個連 bridge 都沒放進去；bridge 成功後 blue 89%、red 83% (§7.6)
- 手臂幾乎沒有完全靜止 (失敗 episode 靜止比例 0.1%)；使用者肉眼看到的「停住/抖動」應是小幅來回移動
- **暗光較差**：強度 2500-4333 成功 26%，其他 44-47%；色溫無影響 (§7.7，三組合併，僅供參考)
- v1 錄製設定與評估檔逐行比對：除位置範圍 (±5 vs ±3 cm，刻意) 與任務文字比例 (ACT 不讀) 外完全相同 → **目前的失敗不是分布差異**

**正在跑** (背景，依序)：
1. `/c/pai/chain4.sh` (log `/c/pai/chain4.log`)：act_v1 nas50 帶 lift 紀錄 (`x4_v1_nas50_lift`，4 env，50 eps)，14:04 UTC 開始。chain3 已在 nas25 後停掉 (nas100 取消)
2. `/c/pai/chain5.sh` (log `/c/pai/chain5.log`，副本 `notes/act/raw/rollout/chain5.sh`)：等 nas50_lift 結束就停掉 chain4 (不讓它訓練)，跑 4 組逐步 trace rollout
   (act_v1 nas50 / nas25 / nas100、act_v1_te，各 8 eps，`--trace_dir=outputs/trace/trace_v1_<name> --trace_image_every=12`)，然後在 WSL 訓練 `act_v1_aug`
- 預估：nas50_lift 約 15:00 UTC、trace 約 15:40、act_v1_aug 訓練約 19:30 UTC 完成 (log `outputs/train_act_v1_aug.log`)
- 已完成：te 4 env 19/50 (§8.4)；nas25 4 env **1/50** (jsonl 已複製到 `raw/rollout/act_v1_nas25_x4_rollout_20261205-212002.jsonl`，尚未寫進 experiment_log)

**為什麼加 trace**：使用者肉眼看到 policy 一直抖動、夾不準、在籃子上方卡很久不放。trace (commit `e566f1b`) 每步記錄動作、關節、手爪位置、夾爪寬度、方塊位置、是否新 chunk，並每 12 步存縮小的相機畫面。
分析：`python3 notes/act/raw/trace/analyze_trace.py --demo datasets/local/toyblocks_v1_evalcenter <trace dirs> --figures notes/act/raw/trace/figures`
(trace 目錄先從 `/c/pai/physical-ai26-course-project/outputs/trace/` 複製到 WSL；示範資料的關節速度反轉基準 0.64 次/s)。要回答的問題：抖動是否集中在換 chunk 的那一步 (可能解釋 nas25)、夾取時手與方塊的偏移、放開前在籃子上方停多久。

## 2. 背景

- 課程：NYCU Physical AI 期末專題，作業說明在 `../../../docs/Course Project Spec.pdf` (repo 外的上層資料夾)；主題是 evaluation feedback loop (收資料 → 訓練 → 評估 → 驗證找缺口 → 改進)
- 小組選 Toy Blocks；每 2 人各試一個模型，我們負責 **ACT**；會在 meeting 整合
- 報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 本地分支 `act`，**不推到 GitHub**；不用 HF / W&B (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)
- Commit 訊息不要加 AI co-author
- 使用者在意速度：希望實驗/測試快一點，長時間工作盡量排成自動執行的鏈 (`/c/pai/chain*.sh`) 在背景跑

## 3. 環境 (重要，別重新摸索)

| 用途 | 位置 | 環境 |
|---|---|---|
| 改 code、訓練、資料驗證 | WSL: `~/VSCode/Physical-AI/Final_Project/physical-ai26-course-project` (主 repo) | `.venv` (`make install-gen`；torch cu128) |
| 錄製、rollout、state machine 診斷 (需要 Isaac Sim) | Windows: `C:\pai\physical-ai26-course-project` (第二份 clone) | `.venv-sim` (Windows 原生) |

- **WSL2 不能跑 Isaac Sim** (沒有 NVIDIA Vulkan)。WSL 裡 C 槽在 **`/c`** (不是 `/mnt/c`)。
- 從 WSL 呼叫 Windows：`cd /c/pai && cmd.exe /c "C:\pai\sim.cmd <script> <args>" > /c/pai/xxx.log 2>&1` (用 Bash 的 `run_in_background`)
  - `C:\pai\sim.cmd` = Windows 版 `sim_env.sh` (EULA、`PYTHONUNBUFFERED=1`、`HF_LEROBOT_HOME`、切到 repo 根目錄)
  - 參數含引號或大括號時寫成 `.cmd` 檔再執行 (範例 `C:\pai\exp_yawpi2.cmd`)
  - 多個 rollout 依序跑：寫成 bash 鏈 (範例 `/c/pai/chain3.sh`，副本在 `notes/act/raw/rollout/`)。**不要同時跑兩個 Isaac Sim** (16 GB GPU，4 env rollout 已用約 14.7 GB)
  - 停掉 Windows 上的 rollout：`powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*rollout.py*" }'` 找 PID，`taskkill.exe /PID <pid> /T /F`；同時用 TaskStop 停掉 WSL 端的鏈
- **一律開 GUI，不要加 `--headless`** (Windows 上必定崩潰)。
- 程式碼同步：WSL 主 repo commit 後，在 Windows clone 執行
  ```
  powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act'
  ```
  不要用全域 `safe.directory "*"`。正在跑的 Python 已載入程式，此時 pull 不影響它。
- 資料搬移：Windows 錄的資料在 `/c/pai/physical-ai26-course-project/datasets/local/<name>`，訓練前 `rsync -a --exclude images` 到 WSL `datasets/local/`。
  checkpoint 反向：`rsync -a outputs/train/<job>/checkpoints/last/pretrained_model /c/pai/physical-ai26-course-project/outputs/train/<job>/`
- 常用指令：
  - 訓練：`uv run lerobot-train --dataset.repo_id=local/<ds> --dataset.root=datasets/local/<ds> --policy.type=act --policy.device=cuda --output_dir=outputs/train/<job> --job_name=<job> --steps=100000 --wandb.enable=false --policy.push_to_hub=false > outputs/train_<job>.log 2>&1` (約 9 steps/s 單獨跑，與模擬共用 GPU 時 6.6-7)
  - rollout：`sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/<job>/pretrained_model --device=cuda --enable_cameras --num_envs 4 --eval_rounds=50 --seed 42 --policy_action_horizon=50`
  - 資料驗證：`uv run python scripts/store.py ingest --dataset datasets/local/<ds>`；`verify --store stores/<ds> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl`；`compare ... --rollout-log <jsonl>`
  - progress 摘要：`python3 notes/act/raw/rollout/progress_summary.py <jsonl>`
- Windows 環境重建：見 `notes/act/windows/` 與 experiment_log §1 (`h5py` 必須 3.14.0)。

## 4. 現有資產

| 項目 | 位置 |
|---|---|
| 資料集 v0 (預設分布，50 eps) | `datasets/local/toyblocks_v0_default` (WSL 與 Windows 都有)；store `stores/toyblocks_v0_default` |
| 資料集 v1 (評估中心 ±5 cm + 評估光照，47 eps，錄製 seed 1) | `datasets/local/toyblocks_v1_evalcenter`；store `stores/toyblocks_v1_evalcenter` |
| checkpoint | WSL `outputs/train/act_v0`、`act_v1` (各有 20k/40k/60k/80k/100k)；Windows `outputs/train/{act_v0,act_v1,act_v1_te}/pretrained_model` (`act_v1_te` = act_v1 改 config.json 的 temporal ensembling 版) |
| 驗證 spec (評估範圍，v0/v1 共用) | `my_specs/object_pose.ttl` (評估中心 ±3 cm，2x2，每格 ≥1)、`my_specs/image_augmentation.ttl` (2500-8000 / 3000-6500 K，3x3，每格 ≥2) |
| rollout 工具修改 | commit `28b2cca`、`41ed2d0`：`scripts/rollout.py` 的 `EpisodeProgress`，jsonl 每個 episode 多 `progress` (各方塊是否在盒內、首次進盒時間、手臂靜止比例/最長靜止、各方塊抬起高度 `lift_m`)。成功判定與評估檔未改 |
| 報告素材 | `notes/act/experiment_log.md` (§1 平台問題、§2 任務分析、§4 state machine 修正、§6 v0/v1、§7 推論消融) + `notes/act/raw/` |

重要 commits (由舊到新)：`ae111b7` torch cu128 + 診斷腳本、`4210a5e` 綠色方塊夾取角度修正、`61d47df` v1 錄製設定 + specs、`28b2cca` rollout progress 紀錄。

## 5. 下一步

**步驟 0**：nas50_lift 結束後，對 nas25 / nas50_lift 兩組 (te 已完成)：
jsonl (路徑在 `C:\pai\rollout_x4_v1_<name>.log` 的 `per-episode log:` 那行，te 是 `outputs/rollout/20261205-184609.jsonl`) 複製到 `notes/act/raw/rollout/act_v1_<name>_x4_rollout_<時間>.jsonl`，
跑 `compare` 與 `progress_summary.py`，寫進 experiment_log §8 (新的一節)。特別看：nas25 失敗時是否也卡在 bridge、還是失敗模式不同 (可能解釋 nas25 為何 0%)；nas50_lift 的 bridge 失敗是 missed 還是 dropped (B1，決定 B2 對策)。nas25 與 nas50_lift 有 `lift_m`，te 沒有。

**使用者決定 (2026-12-05)：以下兩個方向都做**。細節已在第 3 次對話確認 (experiment_log §8)。

### A. 讓 policy 學得更穩

A1. **訓練時影像 augmentation** (`act_v1_aug`)：設定已定 (只留顏色類、brightness 0.5-1.5、無 affine，§8.1)，由 chain4 自動訓練。
- 訓練完：checkpoint rsync 到 Windows，nas50、4 env、50 eps rollout；與 act_v1 nas50 (38-40%) 比較，並看暗光段 (強度 2500-4333) 成功率

A2. **增加資料量** (`v2`)：已定 **維持 ±5 cm、錄進新資料集 `toyblocks_v2_extra`、再錄 50 eps、`--seed 2`**；訓練前與 v1 合併 (約 97 eps)
- 先測多 env 錄製小量 (例如 `--num_demos 8 --num_envs 4`，`docs/data_collection.md` §2，還沒測過)，`store.py ingest` 後確認 episode 數與影像，再大量錄
- 合併兩個 LeRobot 資料集的方法還沒查 (LeRobot 有 `merge_datasets` 類工具，用 Context7 確認)
- 錄完：verify → 訓練 → nas50 rollout，與 act_v1 比較
- **GPU 限制**：Isaac Sim 錄製/rollout 與訓練不要同時跑 (§8.2)，錄製要排在 act_v1_aug 訓練之後或之前

### B. 針對 bridge 的夾取

B1. 量化 bridge 失敗型態：**程式已完成** (commit `41ed2d0`，§8.3)；資料來自 chain4 的 `x4_v1_nas50_lift`
B2. 依結果決定對策 (待與使用者討論)，候選：多錄資料 (A2 本身就會增加 bridge 示範)、提高 bridge 示範比例、或檢查 state machine 在 bridge 階段的示範品質 (例如夾取時手臂是否過快)

### 建議順序 (GPU 一次只做一件事)
1. 步驟 0 分析 (不佔 GPU)；可同時查 A2 的資料集合併方法
2. act_v1_aug 訓練中 (約 18:00 UTC 完成) → rollout 評估
3. A2 多 env 錄製小量測試 → 大量錄 v2 → 訓練 → rollout
4. 依 B1 結果與使用者討論 B2

### 其他候選 (未排程)
- 中間 checkpoint (20k/40k/60k) 的成功率 → 判斷要不要訓練到 100k (可省訓練時間)
- 訓練開 AMP 加速 (使用者這次沒選，之後可再提)
- `chunk_size` 等訓練端消融；nas 在 50 附近再細掃 (例如 40、75)
- v1 錄製 3 次失敗的原因 (未查)

## 6. 已知問題 / 注意事項

- **rollout 不可逐回合重現** (§7.4)；`--num_envs` 不同時初始條件序列也不同。比較設定只看成功率 + Wilson 95% CI。
- **4 env rollout 期間不能同時訓練** (VRAM 溢出，訓練掉到 0.15 steps/s，§8.2)。
- 4 env rollout 每輪要等最慢的 episode (失敗通常是 60 s timeout)，實際只比單環境快約 1.5-2.7 倍；50 eps 約 65 分鐘。
- 錄製單環境約 18 steps/s (寫 PNG 是瓶頸)，約 3 分鐘/episode；與訓練共用 GPU 時約 6 分鐘/episode。
- 訓練 100k steps 約 4-4.5 小時；資料讀取不是瓶頸 (data_s 0.009 vs updt_s 0.19)。
- 診斷腳本：同 `--seed` 加同 `--num_envs` 才是同一組初始條件 (state machine 不看影像，可完全重現)。`--sm_const` 只能覆寫 state machine 模組層級常數。
- `store.py compare` 會在 store 的 `findings/` 與 `figures/compare/` 留下結果檔，測試用的 log 跑完要刪。
- Isaac Sim 的 Top / Right 視角是灰的屬正常；Perspective 多環境時看起來空是因為環境間距 15 m。
- Windows clone 根目錄有 Isaac Sim 產生的 `ucode.elf` (untracked)，未處理。`C:\pai\` 下的 `*.log` 可刪，重要數據已在 `notes/act/raw/`。
