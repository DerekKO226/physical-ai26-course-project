# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間 (UTC+8) 報給使用者。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-12 22:55，第 13 次對話結束)

**這次做了什麼**：act_cs_v1 評估 (§12.7)：動作接近 100%，但選箱子約等於亂選 (300k 見過 11/50、保留 10/50)。離線診斷 (§12.8)：是**死記訓練集** (訓練集上選對 71%，沒訓練過的 sorting_test 只有 39-42%，100k-300k 都一樣)，不是 latent 捷徑。使用者 22:40 選「照建議」：P0 驗證集 → P1 成對資料 (主線)，同時準備 P2 保底。P1、P2 程式都寫好並測過 (180 passed)，commit 在本地 `act` (最後 `a7d0a25`)，沒有推。Windows clone 在 `d193e69` (含 P1；P2 的 rollout 改動還沒 pull)。

**正在跑的東西** (都用 setsid 啟動，不要停；一次只能一個 Isaac Sim)：
- 續訓 act_cs_v1 300k → 600k：pid 2870543，log `outputs/train_act_cs_v1_resume600k.log` (進度條顯示的是剩下的步數)，22:54 時 393k，預估 12-13 06:40 練完。原本的 `chain_cs_resume.sh` 已經停掉 (只停了 bash)
- `/c/pai/adv/chain_cs_next.sh` (log `/c/pai/adv/chain_cs_next.log`)：等 pid 結束 → rollout 600k 見過組合 50 集 (約 1 小時) → 錄 P0 `sorting_val` 40 集 (seed 5，約 1.5 小時) → rsync + check → 印 `all done`。約 09:00 完成
- `/c/pai/adv/chain_cs_paired.sh` (log `chain_cs_paired.log`)：等 chain_cs_next → 測試錄製 `sorting_paired_test` 12 集 (seed 6) → `check_sorting.py --paired` (`outputs/check_sorting_paired_test.log`) → 印 `wait for /c/pai/adv/GO_PAIRED`，**停在這裡等旗標檔** → 正式錄製 `sorting_paired_v1` 300 集 (seed 7) → check → 從頭訓練 `act_csp_v1` 300k
- 新 session 要重新掛 (舊的背景 waiter 會跟著 session 消失)：(a) 等 `chain_cs_paired.log` 出現 `GO_PAIRED|stop|all done`；(b) 400k/500k/600k checkpoint 出現後跑 probe：`.venv/bin/python notes/act/raw/advanced/latent_shortcut.py outputs/train/act_cs_v1/checkpoints/<N>/pretrained_model --root datasets/local/sorting_test --every 1 --offsets 80,100,120,140 --templates outputs/latent/train300k_dec.npz` (看 `all` 那一行的 `z=0 bin`，亂選 33%，300k 是 39%)

**接下來**：
1. 600k rollout + probe 結果寫 §12.9 (預期還是亂選)
2. 驗證集錄完：之後用 `latent_shortcut.py --root datasets/local/sorting_val` 當離線初篩
3. 成對資料測試錄製檢查完：看 `layouts by episode count` 是不是 4 組 × 3 集 (如果第一組少一集，代表啟動時多 reset 了一次)。做關鍵畫面 (同一個佈局、3 種顏色分配) 給使用者看，使用者同意後 `touch /c/pai/adv/GO_PAIRED`
4. P2 訓練 (`sorting_v1_tgt` 已轉好)：等使用者決定時程

**要使用者決定的事** (12-12 22:55 已問，還沒回覆)：
- P1 正式錄製要不要等他看過關鍵畫面 (目前設計：要等，用 GO_PAIRED 把關)
- P2 訓練要不要和 P1 正式錄製同時跑 (我建議同時跑，兩邊都會變慢；或等 P1 錄完再依序跑)
- 資料量實驗的資料量 (之後)

**馬上會踩到的陷阱**：
- 訓練中跑 store.py 和 pytest 要用 `.venv/bin/python`；`uv run` 和 `make test` 會改動套件
- P2 評估前 Windows 要先 pull (`--state_sorting_target` 在 `da9cf6f` 之後)，rollout 要加這個旗標；`--eval_rounds` 是集數不是輪數
- 不要停任何一個 chain 或訓練程式；Windows 上別人開的程式 (例如遊戲) 會拖慢訓練，不要關，告訴使用者

## 計畫全貌

### 目標與時程
- 課程 NYCU Physical AI 期末專題 (spec `../../../docs/Course Project Spec.pdf`)；報告 12-22 截止 (英文 PDF ≤ 15 頁)。我們負責 ACT
- Advanced (spec §2.2 Requirements 1-4)：自訂任務 + 成功條件 + 評估條件、自製環境、改 pipeline、擴充 ontology 資料驗證並驗證資料集
- Entry 結論：act_v6 + te k 0.01，4 個 seed 200/200 (experiment_log §10-11)；已推到組上 fork 分支 `ACT-Eric`

### Advanced 題目 (使用者 12-11 定)
- bridge / cylinder / triangle，6 色每集抽 3 色；3 個箱子位置固定、顏色另排；放進同色箱子。保留 4 組顏色組合 (`sorting.HELDOUT_COLOR_SETS`) 不進示範。只做 ACT；本地 `act` commit 不推。每集 2425 幀 (§12.2-12.4)

### 流程 (← 現在位置)
1-7. 任務、state machine、測試錄製、驗證工具、sorting_v1 300 集 ✔ (§12.2-12.6；資料驗證三軸都 met，門檻 `my_specs/color_sorting/`)
8-9. act_cs_v1 300k 訓練 + 評估 ✔ (§12.7)：選箱約等於亂選 → 離線診斷是死記 (§12.8)
10. **改善 ←**：600k 續訓 (使用者 12-12 18:50 選；預期沒用) → P0 驗證集 → P1 成對資料 (主線) / P2 目標箱子狀態 (保底)
11. 評估三層、資料量實驗 (之後)

### 改善方案 (使用者 12-12 22:40 同意「照建議」)
| | 做法 | 檔案 | 狀態 |
|---|---|---|---|
| P0 | 驗證集 40 集 + 離線 probe (約 10 分鐘取代 4 小時 rollout 初篩) | `raw/advanced/latent_shortcut.py` | 鏈排好 |
| P1 | 同一佈局 (位置 + 光照) 錄 3 集，箱子拉丁方陣，逼 policy 看顏色。總數 300 集 = 100 佈局，和 v1 只差這一個變因 | task `HCIS-ToyBlocksColorSorting-Paired-SingleArm-v0` (`layout_repeats=3`)；`domain_randomization.py` 的 `*_layouts`；`tests/test_paired_layouts.py` | 測試錄製排好，正式錄製等 GO_PAIRED |
| P2 | 把每個積木的目標箱子 one-hot (9 維) 接在 state 後面。成功率應接近 entry，但繞過了比對顏色，保留組合會變得沒意義 | `scripts/advanced/add_sorting_target_state.py` → `datasets/local/sorting_v1_tgt`；rollout `--state_sorting_target`；`tests/test_sorting_target_state.py` | 資料已轉好，還沒訓練 |
| P3 | 只用空間增強 (不能用 hue / saturation) | - | 不優先 |

### 評估設計 (使用者同意)
- 見過組合 `eval/toy_blocks_color_sorting_eval.py`；保留組合 `eval/toy_blocks_color_sorting_heldout_eval.py`；第 7 種顏色還沒做
- 設定：te k 0.01 (config `temporal_ensemble_coeff`、`n_action_steps=1`)、rerender 5、seed 42、4 env、50 集
- 指標：成功率 (Wilson CI) + 每個積木 抬起 / 放對 / 放錯 / 沒進箱，放對比例和亂選 1/3 比 (`raw/advanced/sorting_breakdown.py`)；`store.py compare --spec my_specs/color_sorting/color_assignment.ttl` 依顏色組合分組

### 重要數字
- act_cs_v1：300k 見過 11/50、保留 10/50，放對 39% / 38%；200k 7/50、8/50 (§12.7，`outputs/rollout/cs_v1/*.jsonl`)
- probe：訓練集 71%，sorting_test 300k / 200k / 100k 39% / 40% / 42%；L1 0.016 vs 0.097；|mu| 約 0.003 (§12.8，`outputs/latent/*.npz`)
- 訓練速度約 8-9 steps/s (300k 約 10 小時)；錄製約 28 集/小時 (§12.6)

### 決定 (仍有效)
- 300 集、300k、每 20k 存 checkpoint；資料驗證用新增的 Color Assignment 軸；門檻：每色 >= 30、每組 >= 10，位置和光照照 entry (使用者 12-11)
- 資料量實驗：各自從頭練，資料量之後再定
- 一次只改一個變因；新示範要先測試錄製並給使用者看；每一步都對照 entry 的經驗 (§9-11)
- 使用者睡覺或離開時授權全自動；GPU 不要閒置；不再提供資訊的實驗可以停 (要先問)

### 陷阱
- runbook §6 (setsid、`cmd.exe` 的 stdin、不能邊 rollout 邊訓練)；改 .sh 不能改正在跑的，要另起一條鏈
- 舊 rollout log 沒有 `object_color` factor；位置驗證的 WARNING 是示範 ±5 cm 超出評估 ±3 cm，屬正常
- LeRobot 預設影像增強含 hue / saturation，用在本任務會破壞顏色線索
