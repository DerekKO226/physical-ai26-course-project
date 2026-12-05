# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md (只增不改)。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

最後更新：2026-12-05 11:10 UTC (第 2 次對話結束時)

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

**對話結束時仍在跑** (Windows，`/c/pai/chain3.sh`，log `/c/pai/chain3.log`)：
act_v1 用 4 env (`--num_envs 4`) 跑 te → nas25 → nas100，各 50 episodes，用新版 rollout (有 `progress` 欄位)。
nas50 已完成 (20/50)。預計 2026-12-05 約 14:00 UTC 全部完成。**接手後第一件事：處理這三組結果** (見 §5 步驟 0)。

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
| rollout 工具修改 | commit `28b2cca`：`scripts/rollout.py` 的 `EpisodeProgress`，jsonl 每個 episode 多 `progress` (各方塊是否在盒內、首次進盒時間、手臂靜止比例/最長靜止)。成功判定與評估檔未改 |
| 報告素材 | `notes/act/experiment_log.md` (§1 平台問題、§2 任務分析、§4 state machine 修正、§6 v0/v1、§7 推論消融) + `notes/act/raw/` |

重要 commits (由舊到新)：`ae111b7` torch cu128 + 診斷腳本、`4210a5e` 綠色方塊夾取角度修正、`61d47df` v1 錄製設定 + specs、`28b2cca` rollout progress 紀錄。

## 5. 下一步

**步驟 0 (接手後先做)**：chain3 結束後 (看 `/c/pai/chain3.log` 有沒有 `all done`)，對 te / nas25 / nas100 三組：
jsonl (路徑在 `C:\pai\rollout_x4_v1_<name>.log` 的 `per-episode log:` 那行，te 是 `outputs/rollout/20261205-184609.jsonl`) 複製到 `notes/act/raw/rollout/act_v1_<name>_x4_rollout_<時間>.jsonl`，
跑 `compare` 與 `progress_summary.py`，寫進 experiment_log §7 (新的一節)。特別看：nas25 失敗時是否也卡在 bridge、還是失敗模式不同 (可能解釋 nas25 為何 0%)。

**使用者決定 (2026-12-05)：以下兩個方向都做**。開始前先跟使用者確認標「待確認」的細節。

### A. 讓 policy 學得更穩

A1. **訓練時影像 augmentation** (`act_v1_aug`)
- 同 v1 資料、同其他設定，加 `--dataset.image_transforms.enable=true` (LeRobot 預設：每張圖隨機取最多 3 種，brightness 0.8-1.2、contrast 0.8-1.2、saturation 0.5-1.5、hue ±0.05、sharpness 0.5-1.5、affine ±5° / 平移 5%)
- 目的：改善暗光 (§7.7) 與 leaderboard 未公開光照的穩健度
- 評估：nas50、4 env、50 eps；與 act_v1 nas50 (38-40%) 比較，並看暗光那段的成功率
- 待確認：affine (平移/旋轉) 可能干擾精確夾取，要不要關掉只留顏色類變換
- 約 4.5 小時訓練 + 1 小時 rollout

A2. **增加資料量與密度** (`v2`)
- 錄更多 v1 分布的資料 (例如再 50 eps，合計約 100)
- **錄製一定要換 seed** (例如 `--seed 2`)：v1 用 `--seed 1`，同 seed 會重複同樣的初始條件
- 待確認：(a) 範圍維持 ±5 cm 還是改 ±3 cm (評估區域密度 ×3，但對未公開設定較弱)；(b) 錄進新資料集，還是用 `--resume` 接在 v1 的副本後面 (`--resume` 與 LeRobot recorder 的搭配還沒測過)；(c) 數量
- 加速：state machine 錄製支援 `--num_envs N` 平行錄 (`docs/data_collection.md` §2，只存成功的 env)，**還沒測過**；先用小量 (例如 `--num_demos 8 --num_envs 4`) 確認資料正確 (`store.py ingest` 後看 episode 數、影像) 再大量錄
- 錄完：verify → 訓練 → nas50 rollout，與 act_v1 比較

### B. 針對 bridge 的夾取

B1. 先量化 bridge 失敗的型態：在 `EpisodeProgress` 加每個方塊的最大抬起高度 (類似 `diagnose_state_machine.py` 的 lift，> 5 cm 視為夾起)，分辨 **沒夾到 (missed)** 與 **夾起後掉落 (dropped)**；需要再跑一次 nas50 rollout (4 env, 50 eps)
B2. 依結果決定對策 (待與使用者討論)，候選：多錄資料 (A2 本身就會增加 bridge 示範)、提高 bridge 示範比例、或檢查 state machine 在 bridge 階段的示範品質 (例如夾取時手臂是否過快)

### 建議順序 (GPU 排程)
1. 步驟 0 (分析，不佔 GPU)
2. 同時：WSL 訓練 A1 (`act_v1_aug`)；Windows 先測 A2 的多 env 錄製小量，OK 就大量錄 v2 (兩者共用 GPU 會各慢約 30%，可接受)
3. 加入 B1 的高度紀錄 (改 code + `make test` + 同步 Windows)，A1 訓練完用新版 rollout 評估 act_v1_aug，同時取得 bridge 失敗型態
4. v2 錄完 → 訓練 → rollout

### 其他候選 (未排程)
- 中間 checkpoint (20k/40k/60k) 的成功率 → 判斷要不要訓練到 100k (可省訓練時間)
- 訓練開 AMP 加速 (使用者這次沒選，之後可再提)
- `chunk_size` 等訓練端消融；nas 在 50 附近再細掃 (例如 40、75)
- v1 錄製 3 次失敗的原因 (未查)

## 6. 已知問題 / 注意事項

- **rollout 不可逐回合重現** (§7.4)；`--num_envs` 不同時初始條件序列也不同。比較設定只看成功率 + Wilson 95% CI。
- 4 env rollout 每輪要等最慢的 episode (失敗通常是 60 s timeout)，實際只比單環境快約 1.5-2.7 倍；50 eps 約 65 分鐘。
- 錄製單環境約 18 steps/s (寫 PNG 是瓶頸)，約 3 分鐘/episode；與訓練共用 GPU 時約 6 分鐘/episode。
- 訓練 100k steps 約 4-4.5 小時；資料讀取不是瓶頸 (data_s 0.009 vs updt_s 0.19)。
- 診斷腳本：同 `--seed` 加同 `--num_envs` 才是同一組初始條件 (state machine 不看影像，可完全重現)。`--sm_const` 只能覆寫 state machine 模組層級常數。
- `store.py compare` 會在 store 的 `findings/` 與 `figures/compare/` 留下結果檔，測試用的 log 跑完要刪。
- Isaac Sim 的 Top / Right 視角是灰的屬正常；Perspective 多環境時看起來空是因為環境間距 15 m。
- Windows clone 根目錄有 Isaac Sim 產生的 `ucode.elf` (untracked)，未處理。`C:\pai\` 下的 `*.log` 可刪，重要數據已在 `notes/act/raw/`。
