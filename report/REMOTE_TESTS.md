# 交給其他機器執行的項目（Entry Level 報告用）

本機（macOS）只負責整理資料與撰寫報告，**不跑模型推論、評測、訓練或 smoke test**。下列項目需要有 NVIDIA GPU 且裝好 Isaac Sim 的機器，或需要組員提供既有檔案。

每一項都註明對應報告的哪張圖或哪個段落。完成後請把指定的檔案放進 `report/incoming/<項目編號>/`，或直接傳給負責整理報告的人。

| 編號 | 項目 | 類型 | 必要性 | 對應報告 |
|---|---|---|---|---|
| 1 | act_v6 訓練 loss 曲線 | 提供既有 log，不必重訓 | ✅ **已完成** | Figure 4（`fig_loss_v0_v1_v6.png`） |
| 2 | LeRobot dataset visualizer 截圖 | 只需要瀏覽器 | ✅ **已完成** | Figure 3（`wrist_front.png`、`actions_observations.png`） |
| 3 | 修正後模擬器上的 act_v6 rollout 影片 | 需要模擬器 | ✅ **已完成** | Figure 10（`fig_rollout_frames.png` 已改用修正後影片） |
| 4 | v2b 加上 temporal ensembling 的重評 | 需要模擬器 | ✅ **已完成**：假設成立 | §4.2 失敗分析、Figure 9b |
| 5 | act_v6 與 avg003 的完成時間比較 | 需要模擬器 | ✅ **已完成**：仍分不出 | §4.2 Table 5、§5 限制 |

---

## 1. act_v6 訓練 loss 曲線（請 Eric 提供，不需重訓）

> **✅ 已完成（2026-12-17，Eric）**：由原始 `outputs/train_act_v6.log` 擷取，放在
> `report/data/eric/train/act_v6_loss.txt`（1000 行，每 200 步一行，最終 loss 0.027，訓練中途沒有續訓）。
> `fig_loss()` 已加上 v6 曲線，佔位圖已刪除，Figure 4 與 §3 的說明已更新。以下內容保留作為紀錄。

**目的**：Figure 4 目前只有 act_v0 和 act_v1 的完整 loss 曲線（`report/data/eric/train/act_v{0,1}_loss.txt`）。act_v6 只記錄了最終 loss 0.027。

**做法**：在當初訓練 act_v6 的機器上，找 `lerobot-train` 的 stdout log。格式與 `act_v0_loss.txt` 相同，每行有 `step:... loss:...`。可能的位置：
- `outputs/train_act_v6.log`
- 鏈腳本 `chain28.sh` 導出的 log
- 用以下指令搜尋：`grep -l "act_v6" outputs/*.log`

這次訓練是 `--wandb.enable=false`，所以 W&B 上沒有紀錄。

**回傳**：`act_v6_loss.txt`（200k 步，每 200 步一行）。

**收到後**：放進 `report/data/eric/train/`，在 `make_figures.py` 的 `fig_loss()` 加上 v6 這條線，並移除 `placeholder_loss_v6.png`。

**找不到 log 時**：不要重訓，在報告中保留 v0/v1 曲線，並註明 v6 只有最終值。

> **評估機查核（2026-12-16）**：評估用的機器（RTX 4090）上沒有這份 log；`ACT-Eric` 分支的
> `notes/act/raw/train/` 也只存了 `act_smoke`、`act_v0`、`act_v1` 三份。依 `notes/act/raw/rollout/chain28.sh`
> 第 46 行，act_v6 的 stdout 導到 Eric 機器（Windows + WSL，工作目錄 `/c/pai`）上的
> `outputs/train_act_v6.log`，從未進版控。這一項仍需要 Eric 本人提供。

## 2. LeRobot dataset visualizer 截圖（只需要瀏覽器）

> **✅ 已完成（2026-12-16）**：截圖已放進 `report/figures/wrist_front.png`（wrist 與 front
> 兩路影片並排，t ≈ 8 s）與 `report/figures/actions_observations.png`（`action`、
> `observation.state` 曲線），報告 Figure 3 已改用這兩張圖，佔位圖已刪除。
> 以下步驟保留作為重製說明。

**目的**：規格 §6.3 要求「Provide visualizations of the collected data using the provided tool」。

**步驟**：
1. 先登入 Hugging Face，再直接開啟
   https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FEric-Hong%2Ftoyblocks-collection-act-v6%2Fepisode_0
   （未登入時曾出現 `Failed to fetch ... (HTTP 502)`，登入後重新整理即可載入）。
2. **瀏覽器視窗寬度要約 1600 px 以上。** 這個資料集有 `observation.images.wrist`
   與 `observation.images.front` 兩路影片：視窗夠寬時兩者左右並排；視窗較窄時會改成
   上下堆疊（wrist 在上、front 在下），一個畫面只看得到其中一支，需要往上捲。
3. 確認畫面同時包含兩路影片，以及下方的 `action`、`observation.state` 曲線
   （曲線在影片與 language instruction 下方，可能需要捲動或縮小頁面比例）。
4. 截一張完整畫面（PNG，寬度至少 1600 px）。episode 0 長 37.92 s（2,274 幀），
   最好選夾爪靠近綠色積木的時刻（約 6–8 s）。
5. 若 Space 無法載入，改用本機版：在一般環境（`make launch-gen`）執行

   ```bash
   hf download Eric-Hong/toyblocks-collection-act-v6 --repo-type dataset \
     --revision 288aa9f868a1099ad164ba37af6ddb2e6f397881 --local-dir datasets/Eric-Hong/toyblocks-collection-act-v6
   lerobot-dataset-viz --repo-id Eric-Hong/toyblocks-collection-act-v6 \
     --root datasets/Eric-Hong/toyblocks-collection-act-v6 --episode-index 0 --num-workers 0
   ```

   這需要有桌面環境。

**產出**：影片區與曲線區各截一張，分別存為 `figures/wrist_front.png`、
`figures/actions_observations.png`（報告 Figure 3a、3b）。

## 3. 修正後模擬器上的 act_v6 rollout 影片（建議）

> **✅ 已完成（2026-12-16，RTX 4090，Linux headless）**：在 `ACT-Eric` `a45a885` 的 worktree 上執行，
> 並把該 worktree 的 `packages/simulator/src` 放在 `PYTHONPATH` 最前面（共用的 `.venv-sim` 以 editable
> 方式裝的是 main checkout 的 simulator）。權重 SHA-256 執行前後都是 `ac4fe4fdcf61…`。結果 3/3 成功，
> 三塊積木進盒時間（綠／藍／紅）：ep0 11.77／24.30／36.83 s、ep1 11.87／24.45／37.05 s、
> ep2 11.93／24.67／36.95 s。
> - 回傳檔案在 `report/incoming/3/`：`ep00{0,1,2}_success.mp4`（不進版控，見 `report/.gitignore`）、
>   `act_v6_fixed_seed42.jsonl`、`command.txt`。
> - `make_figures.py` 的 `fig_frames()` 已改讀 `report/incoming/3/ep001_success.mp4`（影片不存在時跳過），
>   Figure 10 與 §4.2 的說明已更新。

**目的**：Figure 10 使用的 `act_v6_te_seed42_ep001.mp4` 是 2026-12-10 錄的，早於課程修正 #4（阻尼、seeding、rerender）。報告的最終數字都來自修正後的 `60e3e6e`，所以最好換成修正後的畫面。這一項不影響任何數字。

**環境**：main 的 `scripts/rollout.py` 沒有 `--video_dir`。請使用 `ACT-Eric` 分支：它已合併 #4（merge `81e3eae`），而且提供 `--video_dir`。

```bash
git fetch origin ACT-Eric && git worktree add ../pai-act-eric origin/ACT-Eric
cd ../pai-act-eric
hf download Eric-Hong/act-toyblocks-entry --revision 16a9bad14ed423f365fc5e2540e61b76f082cd2b \
  --local-dir checkpoints/eric-entry
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/eric-entry --device=cuda --enable_cameras \
  --num_envs 1 --eval_rounds 3 --seed 42 --video_dir outputs/videos/act_v6_fixed
```

- Linux 可以加 `--headless`；Windows 不要加，會崩潰。
- 執行前請先核對權重：`model.safetensors` 的 SHA-256 開頭應為 `ac4fe4fdcf61`。

**回傳**：
- `outputs/videos/act_v6_fixed/` 中的 3 支 mp4。
- 這次 rollout 的 jsonl：路徑是 stdout 中 `per-episode log:` 後面那一行。

**收到後**：把 `make_figures.py` 中 `fig_frames()` 的影片路徑換成新影片，重跑後更新 Figure 10 的說明。

## 4. v2b 加上 temporal ensembling 的重評（選做）

> **✅ 已完成（2026-12-16，RTX 4090）**：在 main `60e3e6e` 的乾淨 worktree 上執行，v2b 權重複製後只改
> `config.json` 的兩個欄位（SHA-256 前後都是 `6542f2d0e402…`）。100 個場景與原本 v2b 的評估逐集完全相同
> （位置差 0.000 mm、光照相同）。每個 seed 約 28–30 分鐘。
> - 結果：69/100 → **88/100**（seed 16180：31 → 45；seed 14142：38 → 43）。修好 27 集、弄壞 8 集，McNemar exact p = 0.0019。
> - 綠色積木 y 偏移 > +3 cm：失敗 22/29 → **3/29**（McNemar p = 2.1 × 10⁻⁵）；其餘場景：9/71 → 9/71（修好 7、弄壞 7）。
> - 判讀：**假設成立**。遠端綠色積木的失敗來自開迴路執行，不是資料不足。
> - 回傳檔案在 `report/incoming/4/`（`v2b_te_seed-{16180,14142}.jsonl`、修改後的 `config.json`）。
>   用 `python3 report/scripts/analyze_remote_tests.py item4` 重算，Figure 9b 由 `make_figures.py` 的 `fig_v2b_te()` 產生。

**目的**：驗證 §4.2 的假設：v2b 在綠色積木偏遠時失敗，是因為開迴路執行 100 步，而不是資料不足。

**做法**：
1. 複製 v2b 的 checkpoint，修改 `config.json`：`"n_action_steps": 1`、`"temporal_ensemble_coeff": 0.01`。
2. 在 main `60e3e6e` 上，用和 `evaluations/act_toy_blocks/run.py` 相同的設定（`--num_envs 4 --eval_rounds 50`）跑加難版評估，seed 16180 與 14142。加難版評估檔是 `evaluations/act_toy_blocks/toy_blocks_collection_wide_eval.py`，請複製到 `private_tasks/`。
3. 每個 seed 約需 25 分鐘（RTX 4090）。

**判讀**：與原本 v2b 的 69/100 逐集配對。若綠色積木 y 偏移超過 +3 cm 的失敗明顯減少，假設成立。

**注意**：v2b 自己的分支測過 ensembling 反而變差（42/90），但那是在修正前測的，結果可能不同。

**回傳**：兩份 rollout jsonl。

## 5. act_v6 與 avg003 的完成時間（選做）

> **✅ 已完成（2026-12-16，RTX 4090）**：使用 `ACT-Eric` `a45a885` 的 rollout（和項目 3 同一個 worktree）。
> 6 次執行的場景、光照、指令都和 `60e3e6e` 上的正式評估逐集相同，成敗也全部一致（都是 50/50）。
> - act_v6：中位數 37.00 s、P95 37.46 s；avg003：中位數 36.98 s、P95 37.44 s。
> - 150 組配對中，act_v6 較快 82、較慢 64、相同 4；sign test p = 0.16；配對差的中位數 −0.07 s。
> - 判讀：**完成時間也分不出兩者**。198 筆示範都是 37.92 s，兩個模型都在重現狀態機固定的節奏。
> - 回傳檔案在 `report/incoming/5/`（`{eric,jackson}_seed-{42,31415,27182}.jsonl`）。
>   用 `python3 report/scripts/analyze_remote_tests.py item5` 重算，報告 Table 5。

**目的**：兩者在 250 回合中都全部成功，需要更細的指標才能分出高下。

**做法**：main 的 rollout log 只記錄成功或失敗，沒有完成時間。可以改用 `ACT-Eric` 分支的 rollout：它的 log 有 `progress.first_in_box_s` 欄位，代表每塊積木第一次進盒的時間。兩個模型都跑：
- 官方評估：seed 42、31415、27182。
- 每個 seed：`--num_envs 4 --eval_rounds 50`。

比較的是成功回合中，最後一塊積木進盒時間的中位數與 P95。

**回傳**：6 份 rollout jsonl。

---

**不需要其他機器的項目**（已在本機完成，只讀檔案，不跑模型）：
- v6 資料集的 `store.py ingest/verify/compare` 與覆蓋率圖：輸出在 `report/data/verify_out/`、`report/figures/coverage_*`。
- 所有統計圖：由 `report/scripts/make_figures.py` 產生。
