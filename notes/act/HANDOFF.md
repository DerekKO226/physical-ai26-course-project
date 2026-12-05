# HANDOFF: ACT x Toy Blocks

開新對話時先讀這份，再讀 [experiment_log.md](experiment_log.md) (實驗細節與報告素材)。

**維護規則**：每次交接時「改寫」本檔成為最新狀態 (不是往後追加)；實驗結果寫進 experiment_log.md。
本檔只放接手所需資訊：現在在哪、怎麼跑、下一步、要注意什麼。

最後更新：2026-12-05 09:50 UTC (第 2 次對話進行中)

---

## 1. 一句話現況

主要結果 (細節 experiment_log.md §6、§7)：
- v0 (預設錄製分布) 0/50；v1 (依評估修正分布) 5/50；覆蓋分析在訓練前就能預測 v0 的失敗
- act_v1 推論消融：temporal ensembling 17/50 (34%)、n_action_steps 50 19/50 (38%)：**重新規劃頻率是目前最大的改善來源**

**進行中 (Windows，依序自動執行)**：`/c/pai/chain3.sh` (log `/c/pai/chain3.log`)
- 使用者決定 (2026-12-05)：rollout 改 `--num_envs 4` 加速 (rollout 本來就不能逐回合重現，只看成功率，所以不需逐回合對照)；nas10 停在 0/14 (部分結果 `raw/rollout/act_v1_nas10_partial14_*.jsonl`)
- 依序：nas50 (先驗證 4 env 成功率與單環境的 38% 一致) → te → nas25 → nas100，各 50 episodes，用新版 rollout (commit `28b2cca`，jsonl 多 `progress` 欄位)。log `C:\pai\rollout_x4_*.log`
- 4 env 約 2.5-3 分鐘/round (4 個 episode)，一組 50 episodes 約 40 分鐘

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
1. [完成] v0/v1 錄製、verify、訓練、rollout、compare (§6)
2. [完成] act_v1 推論消融：te、nas50 (§7)；執行腳本 `/c/pai/overnight.sh` (副本 `notes/act/raw/rollout/overnight.sh`)
3. [進行中] chain2 / chain3 (見 §1)。chain2：nas50 重跑 10 rounds、nas25、nas10。每個 rollout 結束後：jsonl (路徑在 `C:\pai\rollout_<name>.log` 的 `per-episode log:` 那行) 複製到 `notes/act/raw/rollout/`，
   `store.py compare --store stores/toyblocks_v1_evalcenter --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl --rollout-log <jsonl>`，結果寫進 experiment_log §7
4. 之後的候選 (需與使用者討論)：
   - 資料量 (錄更多 v1 資料，例如 100 eps) — §6.11 認為剩下的失敗是能力問題
   - 訓練端：chunk_size (例如 50)、更多 steps
   - v1 錄製 3 次失敗的原因 (未查)
   - rollout 只記成功/失敗，若要部分進度 (放進幾個方塊) 需改 rollout 工具，要先問使用者
   - 「只改位置」第三組 (分開位置/光照影響)

## 6. 已知問題 / 注意事項

- 錄製只有約 18 steps/s (每步寫兩張 PNG)；尚未優化。
- Isaac Sim 視窗的 Top / Right 視角是灰的屬正常 (正交視角對著原點，場景不在那)；Perspective 在多環境時看起來空是因為環境間距 15 m。
- 診斷腳本：同一個 `--seed` 加同一個 `--num_envs` 才是同一組初始條件；改 `num_envs` 會改變序列。
- 診斷腳本的 `--sm_const` 只能覆寫 state machine 模組層級的常數 (例：`_GRASP_YAW_OFFSET_PER_OBJECT`、`_PHASE_DURATIONS_PER_OBJECT`)。
- Windows clone 根目錄有一個 Isaac Sim 產生的 `ucode.elf` (untracked)，未處理。
- `C:\pai\` 下有本次的各種 log (`*.log`)，可刪；重要數據已複製到 `notes/act/raw/`。
