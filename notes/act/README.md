# ACT x Toy Blocks (Eric)

組內分工中 **ACT** 這一條線的成果整理。分支 `ACT-Eric`，最後更新 2026-12-10。

## 0. 一句話結論

**ACT 模型設定全部用 LeRobot 預設值，只改「錄製的示範」和「推論方式」，最後 act_v6 + temporal ensembling 在 4 個評估 seed、200 個互不相同的初始條件下拿到 200/200 (95% CI [98.1%, 100%])。**
評估檔 `eval/toy_blocks_collection_eval.py` 完全沒改。

---

## 1. 整體流程

```
錄製示範                      訓練                         評估
generate.py + state machine → lerobot-train (ACT 預設)   → rollout.py + 助教評估檔
 (錄製分布 + 夾取方式我們改過)   200k steps                    temporal ensembling
        ↑                                                      │
        └──── 看失敗原因 (trace、診斷工具) 決定下一版示範怎麼改 ←──┘
```

這就是作業要的 evaluation feedback loop：每一版都是「評估 → 找出失敗原因 → 只改一個變因 → 重錄 → 重訓 → 重評」。v0 到 v6 共走了 6 輪。

## 2. 模型 (ACT，LeRobot 預設設定)

| 項目 | 設定 |
|---|---|
| 輸入 | wrist + front 兩台相機 (480×640)、9 維關節狀態 (7 軸 + 2 指) |
| 輸出 | 一次預測 100 步 × 8 維動作 (`chunk_size=100`，60 Hz 下約 1.7 s) |
| 影像 backbone | ResNet18 (ImageNet 預訓練，不凍結) |
| Transformer | encoder 4 層、decoder 1 層、512 維、8 heads、feedforward 3200 |
| CVAE | latent 32 維、VAE encoder 4 層 (只在訓練用，推論時 z = 0)、`kl_weight=10` |
| 參數量 | **51.6M** (推論時實際用到約 34.2M，VAE encoder 17.4M 只在訓練用) |
| 訓練 | lr 1e-5、batch 8、dropout 0.1、**200k steps** (約 3.55 epoch，最終 loss 0.027) |
| 推論 | **temporal ensembling**：每步都推論，重疊的預測用 `exp(-0.01·i)` 加權平均 (ACT 論文設定) |

硬體：RTX 5070 Ti 16GB。200k steps 約 7.2 小時。

## 3. 資料集

### 3.1 最終資料 v6 (act_v6 用的)

| 資料集 | 數量 | 錄製 seed |
|---|---|---|
| `toyblocks_v6_extra` | 150 eps | 2 (4 env) |
| `toyblocks_v6_base` | 48 eps | 1 |
| **`toyblocks_v6_merged`** | **198 eps、450,450 幀 (60 fps)、2.8 GB** | |

資料集和 checkpoint 都不在 git 裡 (`.gitignore`)。需要的話直接找我拿：資料 2.8 GB，act_v6 checkpoint 198 MB。

### 3.2 錄製範圍 vs 評估範圍

助教預設的錄製分布和評估分布不一樣 (作業刻意設計的 distribution shift)，**我們把錄製分布改成以評估中心為準**：

| 設定 | 助教預設錄製 | **我們的錄製** | 評估 |
|---|---|---|---|
| green (bridge) 中心 | (3.25, 0.95) | (3.45, 0.82) | (3.45, 0.82) |
| blue (cylinder) 中心 | (3.40, 0.80) | (3.33, 0.82) | (3.33, 0.82) |
| red (triangle) 中心 | (3.50, 0.90) | (3.39, 0.72) | (3.39, 0.72) |
| 位置範圍 (每個方塊 x、y) | ±5 cm | **±5 cm** (刻意比評估寬，應付 leaderboard 沒公開的設定) | ±3 cm |
| 光照強度 / 色溫 | 4500-5500 / 5300-5900 K | **2500-8000 / 3000-6500 K** | 2500-8000 / 3000-6500 K |
| 方塊最小間距 | 8 cm | 8 cm | 8 cm |

- 198 個示範中，三個方塊**同時**落在評估 ±3 cm 內的只有 **15 個 (8%)**；單看一個方塊約 34-39%。
- 評估的 200 個初始條件和訓練示範**沒有任何一個重合**。最接近的那組，三個方塊中至少一個也差 1.05 cm，中位數差 2.1 cm。所以評估測的是「分布內、沒看過的組合」，**不是**分布外泛化。

### 3.3 示範設計的演進 (每版只改一個變因)

| 版本 | 示範的改動 | 為什麼改 (上一版評估看到的問題) |
|---|---|---|
| v0 | 助教預設分布 (只修了 green 夾取角度，見 §4) | baseline |
| v1 | 錄製分布對準評估 (§3.2)，47 eps | v0 完全推廣不到評估位置 |
| v2 | v1 再加 149 eps (共 196) | 想用資料量提升，**結果變差** |
| v3b | 夾取前在方塊上方對準、慢速下降，approach 目標加隨機 0-3 cm 偏移後再修正回來 (DART 式擾動) | policy 手偏了 1-2 cm 不會修正：原本示範一開始就對得很準，學不到「偏了要怎麼修」 |
| v4 (v4short) | 下降到底才閉合夾爪；拿掉示範中手原地靜止的段落 | v3b 的 policy 會在示範靜止的位置卡住不動；blue 閉合太高而夾空 |
| **v6** | **green 的夾取目標往 -x 移 0.6 cm** | 容忍度測試發現 green 往 +x 偏 1.2 cm 一半夾空、往 -x 偏則全部成功，而 policy 剛好偏 +x |

(v5 只做了診斷，沒有正式錄製：改成下降較淺，結果沒有更耐誤差，所以放棄。)

## 4. 程式改了什麼 (相對組上 `main`)

| 檔案 | 改動 | 預設行為有沒有變 |
|---|---|---|
| `packages/simulator/.../toy_blocks_collection_env_cfg.py` | 錄製分布：方塊中心、光照改成 §3.2 的值 | **有變** (錄製分布) |
| `packages/simulator/.../state_machine/toy_blocks_collection.py` | (1) green 夾取角度 0.378 → π/2：state machine 本身成功率 62.5% → 100%<br>(2) 新增常數：pre-grasp 對準/下降、DART 擾動、每個方塊的夾取偏移、各階段時間 | (1) 有變；(2) 新常數**預設關閉**，要用 `--sm_const` 開 |
| `packages/simulator/.../state_machine/overrides.py` (新) | `--sm_const NAME=VALUE` 覆寫 state machine 的模組常數 | 新功能 |
| `scripts/datagen/generate.py` | 加 `--sm_const` | 不加就和原本一樣 |
| `scripts/datagen/diagnose_state_machine.py` (新) | 不錄製，只跑 state machine 量成功率、夾取位置、閉合高度、靜止段 (調示範設計用) | 新工具 |
| `scripts/rollout.py` | 新增選項：`--video_dir` (每個 episode 錄 mp4)、`--trace_dir` (逐步紀錄手/方塊位置與影像)、`--profile_steps` (速度拆解)、`--render_check`、`--rerender_on_reset`；rollout log 多一個 `progress` 欄位 (每個方塊有沒有進盒、抬起高度、閒置時間)；policy 動作佇列加速 (約快 1.24 倍，動作不變) | 不加選項時評估行為和原本一樣 |
| `packages/simulator/.../utils/rollout_log.py` | `write_episode` 可寫 `progress` 欄位 | `store.py compare` 不讀它，不影響 |
| `my_specs/*.ttl` | 資料驗證 spec：物體位置 (評估中心 ±3 cm) 與光照覆蓋 | 新檔 |
| `pyproject.toml` / `uv.lock` | torch 改用 CUDA 12.8 版 | **RTX 50 系列 (Blackwell) 必要**，PyPI 的 cu126 版沒有 sm_120 kernel |
| 已合併助教 commit `99327bf` | reset 後重新渲染 5 次 (修正每輪第一次推論看到上一輪最後一幀的問題) | 組上 `main` **還沒合併**，建議大家都合 |

`eval/` 底下完全沒動。

## 5. 結果

### 5.1 各版本成功率 (評估 seed 42，50 eps)

| 模型 | 資料 | 訓練 | 每 100 步推論 (預設) | 每 50 步推論 | **temporal ensembling** |
|---|---|---|---|---|---|
| act_v0 | v0 50 eps | 100k | 0/50 | | |
| act_v1 | v1 47 eps | 100k | 5/50 | 19/50 | 17/50 |
| act_v2 | v1+v2 196 eps | 100k | | 3/50 | |
| act_v3b | v3b 199 eps | 100k / 200k | | 7/50 / 14/50 | 23/50 / 30/50 |
| act_v4 | v4short 197 eps | 200k | 10/50 | 32/50 | 40/50 |
| **act_v6** | **v6 198 eps** | **200k** | | **43/50** | **50/50** |

![各版本成功率](progress_1210/fig_success.png)

### 5.2 最終結果：換 seed 的泛化測試 (temporal ensembling)

| 評估 seed | act_v6 | act_v4 |
|---|---|---|
| 42 | 50/50 | 40/50 |
| 0 | 50/50 | 44/50 |
| 123 | 50/50 | 41/50 |
| 2026 | 50/50 | 42/50 |
| **合計** | **200/200** [98.1%, 100%] | 167/200 [77.7%, 88.0%] |

- 200 個 episode 的初始位置互不相同。v6 vs v4：Fisher 雙尾 p = 5.5e-11。
- act_v6 沒有任何失敗；act_v4 的失敗 21/25 是 green 先夾空。
- 合併助教的重新渲染修正 (rerender 5) 後重跑 seed 42 和 0：仍是 100/100，修正對結果沒有影響。
- 示範影片：[progress_1210/act_v6_te_seed42_ep001.mp4](progress_1210/act_v6_te_seed42_ep001.mp4) (左腕部、右前方相機)。成功的 episode 中位數約 35 s，評估上限 60 s。

## 6. 主要發現 (報告 Discussion 可用)

1. **錄製分布要對準評估分布**：v0 0% → v1 10%。兩者的訓練 loss 幾乎一樣 (0.026 vs 0.029)，**不能用 loss 判斷**，要用資料覆蓋分析 (`scripts/store.py verify`)，而且在訓練前就能檢查。
2. **推論要更頻繁地重新規劃**：預設每 100 步 (1.7 s) 才看一次畫面，夾取的小偏差無法修正。改成每 50 步或 temporal ensembling 後 10% → 34-38%。最後 temporal ensembling 明顯最好 (act_v6 50/50 vs 每 50 步 43/50，p = 3.4e-4)。
3. **失敗幾乎都是「第一次就夾不起來」**：方塊抬起後掉落的情況很少，問題集中在閉合那一下的位置和高度。
4. **policy 會照抄示範的壞習慣**：示範在某處原地停約 1 秒，policy 就會在那裡卡住；示範閉合太高，policy 就夾空。拿掉靜止段後，卡住完全消失。
5. **夾取容忍度有方向性**：green 往 +x 偏 1.2 cm 一半夾空，往 -x 偏 1.2 cm 全部成功。把示範夾取點往 -x 移 0.6 cm，就讓 80% → 100%。
6. **單純加資料不一定有用**：v1 加 149 eps 成 v2 後，40% 掉到 6%，因為示範設計本身有缺陷，加資料只是放大問題。
7. **評估要換 seed**：同一個 seed 重跑，初始條件大多相同 (46/50)，不能當成新的樣本合併。
8. **單一 episode 的成敗不可重現** (影像渲染有非確定性)，比較設定只能看成功率和信賴區間 (50 eps 約 ±13%)。

## 7. 評估設定說明 (組內比較時請對齊)

- 評估檔：`eval/toy_blocks_collection_eval.py` (未修改)，episode 上限 60 s。
- 錄製和評估都是 **60 Hz** (`step_dt = 1/60`，資料集 `fps = 60`)，相機都是 30 Hz 更新 (每 2 步一張新影像)，兩邊一致，**沒有 FPS 不一致的問題**。
- rollout 是**同步**的：推論算完才走下一步，推論慢只會讓評估跑比較久，不影響結果 (temporal ensembling 實際只有約 10 步/s)。
- `--num_envs 4`；不同的 `--num_envs` 會讓同一個 seed 的初始條件序列不同。
- 建議用 rerender 5 (助教 `99327bf` 的預設)。

## 8. 怎麼重現

以下指令在 repo 根目錄執行。錄製和評估需要能跑 Isaac Sim 的環境 (我們用 Windows 的 sim 環境；Windows 上加 `--headless` 會崩潰，要開 GUI)，訓練用一般的 `uv` 環境。

**1. 錄製 v6 示範** (4 env 約 2 分鐘/episode，198 eps 約 6.5 小時)

```bash
SM='--sm_const _PREGRASP_ALIGN_STEPS=30 --sm_const _PREGRASP_DESCENT_STEPS=70 --sm_const _PREGRASP_PERTURB_MAX_M=0.03'
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_envs 4 --device cuda --enable_cameras --record --use_lerobot_recorder \
  --num_demos 152 --lerobot_dataset_repo_id local/toyblocks_v6_extra --seed 2 $SM \
  --sm_const "_PHASE_DURATIONS_PER_OBJECT=(190,60,30,100,200,50,30)" \
  --sm_const "_GRASP_XY_OFFSET_PER_OBJECT={'green_block': (-0.011, -0.01), 'blue_block': (-0.04, 0.015), 'red_block': (0.0, 0.0)}"
# 再用 --num_demos 48 --lerobot_dataset_repo_id local/toyblocks_v6_base --seed 1 錄一次 (其他參數相同)
```

state machine 失敗的 episode 會自動丟掉，所以實際存下的數量可能比 `--num_demos` 少一點。

**2. 合併資料集** (不要加 `--root`，否則所有來源會讀同一個路徑)

```bash
HF_LEROBOT_HOME=$PWD/datasets uv run lerobot-edit-dataset --repo_id local/toyblocks_v6_merged \
  --operation.type merge --operation.repo_ids "['local/toyblocks_v6_extra', 'local/toyblocks_v6_base']"
```

**3. 訓練** (RTX 5070 Ti 約 7.2 小時)

```bash
uv run lerobot-train --dataset.repo_id=local/toyblocks_v6_merged --dataset.root=datasets/local/toyblocks_v6_merged \
  --policy.type=act --policy.device=cuda --output_dir=outputs/train/act_v6 --job_name=act_v6 \
  --steps=200000 --wandb.enable=false --policy.push_to_hub=false
```

**4. 開 temporal ensembling**：複製 checkpoint，改 `config.json` 的兩個欄位。

```bash
mkdir -p outputs/train/act_v6_te
cp -r outputs/train/act_v6/checkpoints/last/pretrained_model outputs/train/act_v6_te/
python3 - <<'PY'
import json; p = "outputs/train/act_v6_te/pretrained_model/config.json"
c = json.load(open(p)); c["temporal_ensemble_coeff"] = 0.01; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=4)
PY
```

**5. 評估** (4 env、50 eps 約 40-60 分鐘)

```bash
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_v6_te/pretrained_model --device=cuda --enable_cameras \
  --num_envs 4 --eval_rounds=50 --seed 42 --step_hz 0
```

- temporal ensembling **不要加** `--policy_action_horizon`；要測「每 50 步推論」就用原本的 checkpoint 加 `--policy_action_horizon=50`。
- 要錄影就加 `--video_dir=<資料夾>`。

## 9. 還沒做 / 已知限制

- **分布外條件還沒測** (更大的位置範圍、更暗或更亮的光照)。leaderboard 的測試設定沒有公開，這是目前最大的未知數。
- 每 50 步推論還有 7/50 的失敗 (green 4、blue 1、red 2)，temporal ensembling 下沒有失敗。
- act_v6 100k checkpoint 的評估跑到一半，Isaac Sim 沒有錯誤訊息就結束了，原因不明，所以沒有「訓練長度」的對照。
- 示範有夾取前的擾動修正，但**沒有**「夾空後重試」的示範。目前 temporal ensembling 下第一次就夾中，所以沒有影響。

## 10. 檔案導覽

| 位置 | 內容 |
|---|---|
| [experiment_log.md](experiment_log.md) | 完整實驗紀錄 (每個實驗的設定、數據、log 路徑)；開頭有「報告章節對照」 |
| [progress_1210/](progress_1210/) | 12-10 組內 meeting 的進度報告 (md / pdf)、成功率圖、示範影片 |
| [literature.md](literature.md) | 參考文獻筆記 |
| [HANDOFF.md](HANDOFF.md) | 交接筆記 (給接手的 AI agent 看，含本機路徑與操作細節) |
| `raw/` | 原始資料：`rollout/` (所有評估 log 與背景執行腳本)、`diagnose/` (state machine 診斷)、`trace/` (逐步分析與圖)、`record/` (錄製檢查)、`verify/`、`train/` |
| [windows/](windows/) | Windows 上跑 Isaac Sim 的環境設定 |
