# 文獻整理：別人怎麼訓練模仿學習的操作 policy (2026-12-06)

用途：報告的 Related Work，以及選下一步實驗的依據。
來源：SciSpace 搜尋 + 網路搜尋；**只讀了摘要**，數字細節引用前要再查原文。2026 年的論文多為新預印本、引用數低，當作趨勢參考。

## 1. ACT 與常見訓練設定

- **ACT** (Zhao et al. 2023, RSS) https://scispace.com/papers/learning-fine-grained-bimanual-manipulation-with-low-cost-3gvvoumk
  - 每個任務約 50 個示範；模擬任務本來就用**腳本 policy 產生的示範** (和我們用 state machine 相同)
  - chunk 預測 + temporal ensembling 讓動作平滑；CVAE 處理示範間差異
- **Diffusion Policy** (Chi et al. 2023) https://scispace.com/papers/diffusion-policy-visuomotor-policy-learning-via-action-128fu1jl
  - 影像訓練時用隨機裁切 (random crop) 是標準做法；action chunk + receding horizon (每次只執行一部分) 很重要
- **robomimic** (Mandlekar et al. 2021) https://scispace.com/papers/what-matters-in-learning-from-offline-human-demonstrations-iw97wrgpt7
  - 示範品質、觀測設計、訓練設定都會大幅影響結果；是 BC 訓練設計的基準研究
- LeRobot 上比較 DP / ACT / VQ-BeT (2026) https://scispace.com/papers/a-comparative-study-of-imitation-learning-methods-for-hv3y37j0zwv9
  - 加 augmentation 的 DP 最好 (34%)，ACT 訓練不穩定；說明在 LeRobot 上 30-50% 的成功率並不罕見

## 2. 資料量：精準任務需要的示範遠多於 50 個

- **MimicGen** (Mandlekar et al. 2023) https://scispace.com/papers/mimicgen-a-data-generation-system-for-scalable-robot-4zjqj4krsa
  - 由約 200 個人類示範在模擬中自動產生 5 萬多個示範 (18 個任務)；高精度任務也能訓練成功。模擬中「大量自動產生」是主流
- **ALOHA Unleashed** (Zhao et al. 2024, CoRL) https://arxiv.org/abs/2410.13126
  - 5 個實機任務共 26,000+ 個示範，每個任務一個 Diffusion Policy
- **The Curse of Precision** (2026) https://scispace.com/papers/the-curse-of-precision-a-data-scaling-law-for-high-precision-xueu7gsstdpa
  - 要求的精度越接近極限，所需示範數超指數成長。與我們「容許誤差只有 1-2 cm」的發現一致
- **Is Diversity All You Need** (2025) https://scispace.com/papers/is-diversity-all-you-need-for-scalable-robotic-manipulation-ocilel6pbplw
  - 多樣性不一定越多越好；單一任務下，示範的一致性也很重要 (state machine 示範一致性高，是優點)

## 3. 修正示範：只用成功示範，policy 不會從失誤中恢復

- **DART** (Laskey et al. 2017) https://scispace.com/papers/dart-noise-injection-for-robust-imitation-learning-4tn99m9es3
  - 錄示範時對專家的動作**加雜訊**，讓專家示範「如何從偏離中拉回」；記錄的是專家的正確動作。適合腳本專家
- **DAgger / HG-DAgger** (Kelly et al. 2019) https://scispace.com/papers/hg-dagger-interactive-imitation-learning-with-human-experts-16cjfm8fsf
  - 讓 policy 自己跑，出錯時專家接手，只記錄接手的片段，加入資料重新訓練
- **IntervenGen** (Hoque et al. 2024) https://scispace.com/papers/intervengen-interventional-data-generation-for-robust-and-5fvlncg4ei
  - 在模擬中自動產生大量「介入修正」資料，提高對分布偏移的穩健度
- **Kintsugi-VLA** (2026) https://scispace.com/papers/kintsugi-vla-turning-failed-robot-rollouts-into-recovery-wy2tre9grpxo
  - 模擬 pipeline 通常丟掉失敗的 rollout；他們從失敗狀態精確還原、讓特權專家接手產生修正資料 (比均勻取樣多 5.8-6.7 個百分點)
- **FLARE** (2026) https://scispace.com/papers/flare-a-failure-aware-framework-for-autonomous-correction-nuntzmaamr8s
  - 明確指出：只用「沒有失敗的示範」訓練，policy 無法處理夾空、掉落等常見錯誤；用 Retry / Reset 資料補上
- **CCIL** (Ke et al. 2023) https://scispace.com/papers/ccil-continuity-based-data-augmentation-for-corrective-2chmuzfhcs
  - 不需專家互動，用學到的動力學模型產生修正標籤；在精細夾取上有效

## 4. 依評估結果有針對性地補資料

- **Mulligan** (2026) https://scispace.com/papers/mulligan-performance-guided-data-collection-for-efficient-on-b0ebqaw6u22q
  - 失敗常集中在一小部分初始狀態；把示範集中在這些狀態，比均勻收集更有效

## 5. chunk 交界的抖動

- **Bidirectional Decoding** (Liu et al. 2024) https://scispace.com/papers/bidirectional-decoding-improving-action-chunking-via-closed-783nm8t9uhkc
  - chunk 長度是一致性與反應性的取捨；推論時在多個候選 chunk 中挑與前一段最一致的
- **Real-Time Chunking** (Black et al. 2025, NeurIPS) https://arxiv.org/abs/2506.07339
  - 把換 chunk 當成 inpainting：已確定要執行的動作凍結，只補剩下的部分 (適用 diffusion / flow policy，不適用 ACT)
- **Action-Chunk Filtering for ACT** (2026) https://scispace.com/papers/stabilizing-action-chunking-transformers-for-robotic-sxszrnvcsujn
  - 實機 ACT 也有高頻抖動與 chunk 交界不連續；用後處理濾波平滑
- **Adaptive Action Chunking** (2026) https://scispace.com/papers/adaptive-action-chunking-at-inference-time-for-vision-menpkdhzvr0u
  - chunk 太短會在模式間跳動 (mode-jumping)、太長反應慢；依動作熵動態調整。與我們 nas25 的觀察一致

## 6. 其他

- **ResiP** (Ankile et al. 2024) https://scispace.com/papers/from-imitation-to-refinement-residual-rl-for-precise-visual-5ixiu8p30bym
  - 在 BC policy 上用 RL 學殘差修正，取得 BC 學不到的局部修正行為；需要獎勵設計與大量模擬，對本專題時程較重

## 與本專題發現的對應 (experiment_log §8.7)

| 我們的發現 | 文獻的對應做法 |
|---|---|
| 夾取位置誤差 2.5-6 cm，容許只有 1-2 cm | 精準任務需要大量資料 (MimicGen、Curse of Precision) → A2 多錄資料 |
| 夾空後照節奏重播、不修正 | 成功示範沒有修正行為 (FLARE)；DART、HG-DAgger、IntervenGen、Kintsugi-VLA 補修正資料 |
| bridge 失敗集中在部分初始位置 (弱證據) | Mulligan：針對失敗集中的初始狀態補示範 |
| chunk 交界跳動，nas25 抖動最嚴重 | temporal ensembling、BID、ACF；Adaptive chunking 指出 chunk 太短會 mode-jumping |
| 暗光成功率較低 | 顏色 augmentation (A1)、Diffusion Policy 的影像 augmentation |
