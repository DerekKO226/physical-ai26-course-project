# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

最後更新：2026-12-04 19:15 UTC (第 2 次對話進行中)

---

## 1. 一句話現況

正在做 **v0 vs v1 對照實驗** 與 **ACT 推論設定消融** (設計與結果見 experiment_log.md §6)。
- v0：資料 50 eps (評估範圍覆蓋 0%)，`act_v0` 已訓練；rollout 進行到 46/50 時 0 成功
- v1：資料 47 eps (覆蓋 100%)，`act_v1` 已訓練 (loss 0.029)
- **使用者睡覺期間自動執行 (2026-12-04 19:10 UTC 起，到台灣時間 12-05 中午)**：`/c/pai/overnight.sh` (log `/c/pai/overnight.log`)
  依序：等 v0 rollout 結束 → rollout `act_v1` → `act_v1_te` (temporal ensembling coeff 0.01、n_action_steps 1；checkpoint 是 act_v1 的複製改 config.json) → `act_v1` + `--policy_action_horizon=50`。
  每個 log 在 `C:\pai\rollout_<name>.log`，jsonl 路徑寫在 log 的 `per-episode log:` 那行。
- 每個 rollout 結束後：jsonl 複製到 `notes/act/raw/rollout/`，跑 `store.py compare`，寫進 experiment_log §6

## 2. 背景

- 課程：NYCU Physical AI 期末專題，作業說明在 `../../../docs/Course Project Spec.pdf` (repo 外的上層資料夾)
- 小組選 Toy Blocks；每 2 人先各自試一個模型，我們負責 **ACT**；下週 meeting 討論進度並整合
- 報告截止 **2026-12-22** (英文 PDF，15 頁內)
- 目前全部在本地自己玩：本地分支 `act`，**不推到 GitHub**；不需要 HF / W&B 帳號 (訓練加 `--wandb.enable=false --policy.push_to_hub=false`)
- Commit 訊息不要加 AI co-author

## 3. 環境 (重要，別重新摸索)

| 用途 | 位置 | 環境 |
|---|---|---|
| 改 code、訓練、資料驗證 | WSL: `~/VSCode/Physical-AI/Final_Project/physical-ai26-course-project` (主 repo) | `.venv` (`make install-gen` 已裝；torch 已是 cu128) |
| 錄製、rollout、state machine 診斷 (需要 Isaac Sim) | Windows: `C:\pai\physical-ai26-course-project` (第二份 clone) | `.venv-sim` (Windows 原生) |

- **WSL2 不能跑 Isaac Sim** (沒有 NVIDIA Vulkan)，所以模擬一定在 Windows 跑。
- WSL 裡 C 槽掛在 **`/c`** (不是 `/mnt/c`)。
- 從 WSL 呼叫 Windows：`cd /c/pai && cmd.exe /c "C:\pai\sim.cmd <script> <args>" > /c/pai/xxx.log 2>&1`
  - `C:\pai\sim.cmd` = Windows 版 `sim_env.sh` (設 EULA、`PYTHONUNBUFFERED=1`、`HF_LEROBOT_HOME`，切到 repo 根目錄)
  - 參數含引號或大括號時，寫成 `.cmd` 檔再執行 (範例：`C:\pai\exp_yawpi2.cmd`)
- **一律開 GUI，不要加 `--headless`** (Windows 上必定崩潰)。
- 程式碼同步：WSL 主 repo commit 後，在 Windows clone 執行
  ```
  powershell.exe -NoProfile -Command 'Set-Location C:\pai\physical-ai26-course-project; $w="//wsl.localhost/Ubuntu-24.04/home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project"; git -c "safe.directory=%(prefix)$w" -c "safe.directory=$w" pull -q --ff-only wsl act'
  ```
  不要用全域 `safe.directory "*"` (會被權限檢查擋下，也不安全)。
- 資料搬移：Windows 錄的資料在 `/c/pai/physical-ai26-course-project/datasets/local/<name>`，訓練前 `rsync -a --exclude images` 到 WSL repo 的 `datasets/local/`。
  checkpoint 反向複製到 Windows clone 的 `outputs/train/<job>/pretrained_model` 再 rollout。
- Windows 環境若要重建：檔案備份在 `notes/act/windows/`。`install_sim_windows.ps1` 只負責前三步 (torch、isaacsim、Isaac Lab)，
  之後要手動：`uv pip install --python .venv-sim\Scripts\python.exe --no-deps --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-sim-windows.txt`，
  再 `uv pip install --no-deps -e packages\simulator`。`h5py` 必須是 3.14.0 (清單已寫好)。

## 4. 已完成

| 項目 | 結果 / 位置 |
|---|---|
| 訓練環境 (WSL) | torch cu128，`make test` 136 passed |
| 模擬環境 (Windows) | Isaac Sim 5.1 + Isaac Lab + LeIsaac + LeRobot 0.4.4 |
| 流程測試 | 錄 `local/toyblocks_smoke` (2 eps) → ACT 2000 steps (`outputs/train/act_smoke`) → rollout 0/2 |
| state machine 診斷工具 | `scripts/datagen/diagnose_state_machine.py` |
| state machine 修正 | 綠色方塊夾取角度 0.378 → π/2，32/32 成功 (commit `4210a5e`) |
| 報告素材 | `notes/act/experiment_log.md` + `notes/act/raw/` |

本地 `act` 分支 commits (由舊到新)：`ae111b7` torch cu128 + 診斷腳本、`e4a15f0` 記 yaw jitter、`5d93677` 記夾取細節、`4210a5e` 綠色方塊角度修正，以及本次加入 `notes/act/` 的 commit。

## 5. 下一步 (v0 / v1 對照實驗)

使用者已決定 (2026-12-04)：
- v0：錄製設定完全不改 (commit `dbf9814` 的狀態)，50 episodes，`--seed 1 --num_envs 1`
- v1：方塊中心改為評估中心 (green 3.45,0.82 / blue 3.33,0.82 / red 3.39,0.72)，範圍維持 ±5 cm (比評估的 ±3 cm 寬，應付 leaderboard 未公開設定)；光照改為評估範圍 (2500-8000、3000-6500 K)；50 episodes
- 兩組訓練、評估設定相同：ACT 預設 (`chunk_size=100`)，100k steps；rollout 50 rounds `--seed 42`
- 「只改位置」的第三組先不做，等 v0/v1 結果再決定

步驟：
1. [完成] v0 錄製 + verify；`act_v0` 訓練 (`uv run lerobot-train --dataset.repo_id=local/toyblocks_v0_default --dataset.root=datasets/local/toyblocks_v0_default --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v0 --job_name=act_v0 --steps=100000 --wandb.enable=false --policy.push_to_hub=false`)
2. [完成] v1 設定 commit (`61d47df`) + 診斷 32/32 + 錄製 47/50 + verify
3. [進行中] `act_v0` rollout：`sim.cmd scripts\rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/act_v0/pretrained_model --device=cuda --enable_cameras --eval_rounds=50 --seed 42`
4. [進行中] `act_v1` 訓練 (同 1 的指令換 v1 資料集與名字)
5. `act_v1` 訓練完：`rsync -a outputs/train/act_v1/checkpoints/last/pretrained_model /c/pai/physical-ai26-course-project/outputs/train/act_v1/` → rollout 同 3 (換路徑)
6. 兩組 rollout jsonl 複製到 `notes/act/raw/rollout/`，跑 `store.py compare --store stores/<v0 或 v1> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl --rollout-log <jsonl>`，結果寫進 experiment_log §6
7. 之後：v1 錄製的 3 次失敗原因 (未查)；ACT 實驗方向 `chunk_size` / `n_action_steps`、temporal ensembling、資料量；「只改位置」的第三組視結果決定

## 6. 已知問題 / 注意事項

- 錄製只有約 18 steps/s (每步寫兩張 PNG)；尚未優化。
- Isaac Sim 視窗的 Top / Right 視角是灰的屬正常 (正交視角對著原點，場景不在那)；Perspective 在多環境時看起來空是因為環境間距 15 m。
- 診斷腳本：同一個 `--seed` 加同一個 `--num_envs` 才是同一組初始條件；改 `num_envs` 會改變序列。
- 診斷腳本的 `--sm_const` 只能覆寫 state machine 模組層級的常數 (例：`_GRASP_YAW_OFFSET_PER_OBJECT`、`_PHASE_DURATIONS_PER_OBJECT`)。
- Windows clone 根目錄有一個 Isaac Sim 產生的 `ucode.elf` (untracked)，未處理。
- `C:\pai\` 下有本次的各種 log (`*.log`)，可刪；重要數據已複製到 `notes/act/raw/`。
