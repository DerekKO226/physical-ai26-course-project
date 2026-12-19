# ACT m1360｜Toy Blocks Collection 加速與泛化

**[下載 m1360 模型權重與前後處理器（Hugging Face）](https://huggingface.co/Mumi5487/toy-blocks-act-m1360)** · [#43 版本檔案](https://huggingface.co/Mumi5487/toy-blocks-act-m1360/tree/0bba18aff952e3b4afdcf676dc7e5c36ec70a15e)

[可直接引用的英文摘要](#report-summary) · [訓練與加速](#method) · [泛化測試](#generalization) · [重現步驟](RUN.md) · [逐場 CSV](episodes.csv) · [舊版 ACT 實驗](../README.md)

**結論**　m1360 在 2026/12/19 的 Public 提交 #43 完成 50/50，耗時 74 分鐘。相較前一版 mean678 的 96 分鐘，兩次官方評測相差 22 分鐘。兩版在本機 100 個相同場景各成功 99 場。後續補錄版 fix19 救回五個舊失敗，卻在全新偏移測試多失敗兩場，因此這個分支保留 m1360 作為加速版。

## Report summary

> We accelerated ACT by changing the timing of the expert action targets during fine-tuning. We kept the current observation and sampled 100 target actions over a longer segment of the demonstration. We resumed the 200k-step checkpoint for 8k updates on 229 trajectories, averaged the final three checkpoints, and retained per-step temporal ensembling. On the public leaderboard, both mean678 and m1360 completed all 50 episodes. The reported runtime decreased from 96 to 74 minutes (22.9%). Across 100 matched local scenes, both policies succeeded in 99 episodes. Median simulated completion time among successful episodes decreased from 29.53 to 26.52 seconds (10.2%). The public runtime difference includes simulator and system costs, so it cannot be attributed entirely to faster motions.

> Adding 36 targeted demonstrations recovered all five previously observed failures. On 120 new matched scenes, however, the original m1360 succeeded in 119 episodes and the augmented policy in 117. Both completed all 100 scenes outside the targeted stress condition. We retained m1360 and report the augmented policy separately.

## Public Leaderboard

| Group 4 提交 | 模型 | 官方成功率 | 官方總耗時 |
|---|---|---:|---:|
| #24 | avg003，原始時間尺度 | 50/50 | 1 h 39 min |
| #40 | mean678，1.20 倍 | 50/50 | 1 h 36 min |
| #43 | **m1360，1.36 倍** | **50/50** | **1 h 14 min** |

資料來自小組官方結果頁，時間按頁面顯示到分鐘。12/19 查閱當下排名 1/5，第二名 1 h 31 min。以上均為 Public，Private 使用不同腳本。官方沒有逐步耗時資料，三次執行也未控制伺服器負載。下列本機結果獨立計算，不能用來預測 Private 分數。

## Method

### 1. 示範與起點

任務為 `HCIS-ToyBlocksCollection-SingleArm-v0`。使用 [ACT-Eric 固定版本](https://github.com/DerekKO226/physical-ai26-course-project/tree/94cb8b11c73985acafd9d5f3c70f0e379c23ff8b) 的模擬器程式、state machine 及 rollout，自行收錄與訓練。每筆軌跡連續將綠色橋形、藍色圓柱、紅色三角形積木放入同一個箱子。成功條件為 60 秒內三塊同時在箱內，沿用[課程判定](../../../eval/toy_blocks_collection_eval.py)。

| 階段 | 資料與權重 |
|---|---|
| v6 | 201 次嘗試保留 200 筆，從頭訓練 200,000 步。每筆 2,275 幀，60 Hz。 |
| avg003 | v6 的 180k、190k、200k 存檔依 20%、30%、50% 混合，作為早期基準。 |
| 229 筆資料 | 原 200 筆加上綠色積木左上 12、右上 9、全區放寬 8 筆，共 520,975 幀。 |
| mean678 / m1360 | **各自從 v6 的 200k 完整訓練狀態出發**，用相同 229 筆再訓練 8,000 步，分別用 1.20 和 1.36 倍目標取樣。各自平均 206k、207k、208k。 |
| edges / guard25 | edges 為 30% avg003 + 70% 未壓縮的 229 筆續訓 220k 存檔。guard25 為 75% m1360 + 25% mean678。 |
| fix19 | 再補 36 筆，回到同一個 v6 200k 起點，以 265 筆、1.36 倍重跑 8,000 步與三檔平均。 |

### 2. 在訓練時壓縮動作時間

給定當前觀測時間 t，對第 k 個預測位置（k = 0…99），[訓練程式](train_speed.py) 把標籤改為專家在 `t + floor(1.36 × k + 0.5)` 的動作。舉例來說，第 0、25、50、99 個位置對應原示範的第 0、34、68、135 幀偏移。模型用同樣的 100 個輸出位置學習推進更遠的動作。超過該回合末端的索引限制在最後一幀，並標記為 padding。程式驗證觀測與原始查詢相同，也在 DataLoader worker 中核對首尾索引。

1.36 是示範時間的取樣倍率。實際執行仍取決於閉迴路修正、物理互動及運算成本。模擬步長、成功條件和逾時限制保持一致。

### 3. 訓練和閉迴路推論

- 每次輸入 1 步的正面與腕部 RGB 影像和 9 維狀態。ResNet-18 和 Transformer 預測 100 步、每步 8 維的動作。
- AdamW，batch 8，學習率 1e-5，weight decay 1e-4，dropout 0.1，KL 權重 10，seed 42。沿用 200k 的正規化統計，續訓每 1,000 步存檔。
- [Checkpoint averaging](average.py) 在匯出時等權混合三份權重，推論只載入一個 ACT。Temporal Ensembling（TE）在推論時對準不同時間點預測的「當前步」動作，作指數加權平均。設定 `temporal_ensemble_coeff=0.003`、`n_action_steps=1`。執行一步後取得新觀測再預測。
- 探索性對照中，mean678 停用 TE 並一次走 4 步只成功 2/4，原設定同批 4/4。1.55 倍版本在兩批一般場景 8/8，遇到 ±6.5 cm 偏移只有 3/4。這些小樣本只用於初選。

## Generalization

### 四版本盲測（blind）

25 個新種子，每個啟動 4 個平行環境。每組 5 個種子、20 個場景。配對使用評測檔雜湊、重繪設定、物件位置、光照和指令。下表每格為成功回合，最後一欄只統計成功回合的模擬時間中位數。

| 模型 | 一般 ±3 cm | ±5 cm | 低光 | ±6.5 cm | ±5 cm 加低光 | 總計 | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| m1360 | 20 | 20 | 20 | 19 | 20 | **99/100** | **26.52** |
| mean678 | 20 | 20 | 20 | 19 | 20 | 99/100 | 29.53 |
| guard25 | 20 | 20 | 20 | 18 | 20 | 98/100 | 27.28 |
| edges | 20 | 20 | 20 | 20 | 20 | 100/100 | 34.50 |

低光組把光源強度從 2,500–8,000 調至 1,200–2,400，色溫維持 3,000–6,500 K。偏移為各積木相對預設位置的 X、Y 範圍。100 組初始位置均不同，未發現與 229 筆示範記錄完全相同的三塊 XY 擺位。這仍不足以排除過擬合。m1360 與 mean678 各有一場失敗，場景不同。

### 補錄是否改善泛化？

從 m1360 的五場失敗發現綠色積木 Y 位置偏低約 4.9–6.3 cm。用新種子在附近重新錄製，每組 12 筆，藍、紅積木各軸仍隨機偏移 ±6.5 cm。綠色積木的相對偏移如下。

| 補錄 | X (cm) | Y (cm) | seed |
|---|---|---|---:|
| 左側 | −6.5 至 −1.8 | −6.5 至 −4.3 | 4820117 |
| 右側 | +0.5 至 +6.5 | −6.5 至 −4.3 | 4821031 |
| 低光 | −3.5 至 +4.5 | −5.6 至 −2.9 | 4823159 |

合計 265 筆、602,875 幀。先回放五個失敗所在的整批場景，再用 30 個全新種子，每種子四場，比較固定的兩版權重。

| 測試 | m1360 | fix19 |
|---|---:|---:|
| 已知失敗所在批次（replay，另計） | 15/20 | 20/20 |
| 新種子前五種條件，各 20 場 | 100/100 | 100/100 |
| 新種子綠色 Y 集中偏移 −6.5 至 −4.3 cm（south） | 19/20 | 17/20 |
| **新種子總計（fresh）** | **119/120** | **117/120** |
| 成功模擬秒數中位數 | 26.533 | 26.550 |
| 本機實際耗時，含啟動與失敗等待 | 3,111.4 s | 3,319.6 s |

fix19 在 south 救回一場，另有三場原本成功的場景未能把綠色放進箱子。兩版成功回合速度相近，但新版受逾時影響，批次實際耗時增加約 6.7%。fix19 另外在四個一般種子各跑 50 場，取得 200/200（series），這組只跑了 fix19。舊案例、盲測與新測試分別呈現，避免重複計數。

### 其他驗證與限制

- pilot32 兩版皆 32/32。pilot50 兩版皆 50/50，共有 26 場能完全配對。audit 的 60 場為後續開發比較，mean678 60/60，m1360 59/60。
- long 使用同一種子連跑 50 場，m1360、mean678 各 50/50，edges 49/50。平行環境重設會產生不同擺位，三版只有 12 場完全相同。另測 outer32，m1360 30/32、edges 31/32。
- 以上是本機受控測試，不能證明 Private 的場景分布。資料表每行是一個模型的一次 rollout，包含同場景多次執行。模擬時間用 `(tracked_steps + 1) / 60`，與官方 50 回合總耗時分開解讀。

[核對各階段及重跑方法](RUN.md) · [評測資料](episodes.csv) · [結果核對程式](verify.py)
