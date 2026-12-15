## 結論先講

我認為你的假說大致正確，但有兩個地方需要修正。

1. **根本瓶頸最可能是有限資料下的關係泛化（relational generalization），加上 ACT 的訓練目標允許捷徑學習。** 模型能利用部分顏色資訊，卻沒有穩定學會可跨場景重用的同色配對規則。
2. **目前的實驗還不能排除 ResNet18 的視覺表徵是重要瓶頸。** 人眼看得到顏色、手寫辨色器能成功，都不代表 ResNet18 最後一層保留了容易讀取的局部顏色與物件對應資訊。
3. **DINOv2 值得測，但我不會直接花 10 小時重訓 DINOv2-ACT。** 先確認它能否在未見佈局上改善配對，再決定是否整合。
4. **如果只剩一次完整訓練機會，我會優先做保持配對關係的顏色排列增強。如果允許改架構，我更看好可學習的 object-centric matching + ACT。** 後者甚至可以利用現有 CST checkpoint。

我已核對 `experiment_log.md`、`HANDOFF.md`、`tower_probe.py` 與相關實驗紀錄。以下是獨立判斷。全程沒有修改檔案或使用 GPU。

---

# 1. 根本問題是什麼？

## 1.1 這個任務其實包含三個不同的學習問題

可以把選箱過程寫成：

\[
z_i=f_{\text{block}}(I,i),\qquad
b_j=f_{\text{bin}}(I,j)
\]

\[
t_i=\arg\max_j \operatorname{similarity}(z_i,b_j)
\]

\[
a_{t:t+99}=\pi(I_t,q_t,t_i)
\]

其中：

- \(z_i\) 是第 \(i\) 個積木的顏色表徵。
- \(b_j\) 是第 \(j\) 個箱子的顏色表徵。
- \(t_i\) 是配對得到的目標箱子。
- \(\pi\) 負責實際控制。

目前 ACT 必須從 action L1 loss 同時學會物件定位、顏色辨識、屬性綁定、跨物件比較，以及機械手臂控制。

| 能力 | 現有證據 | 我的判斷 |
|---|---|---|
| 執行指定目標的動作 | CST 50/50、50/50 | 已充分驗證 |
| 原始影像是否包含足夠資訊 | Visual-CST 92% / 86% | 大致充分 |
| ResNet18 token 是否保留各物件顏色 | 尚未做逐物件 probe | **未知** |
| 能否從 encoder 讀出目標箱子 | csp bridge 55% | 部分可行 |
| 能否泛化配對規則 | aux2 訓練 100%，新場景大幅下降 | 明顯不足 |
| 動作是否穩定使用配對結果 | 反事實測試僅 2/20 場景三集全成功 | 明顯不足 |

最值得注意的是，**現在缺少的是逐物件顏色辨識能力的直接證據。** 現有 probe 測的是配對答案，已經把辨色與關係推理混在一起了。

---

## 1.2 各種可能原因的優先順序

以下強弱代表目前證據支持程度，不代表已經證明因果關係。

| 可能原因 | 證據 | 分析 | 最便宜的區分實驗 |
|---|---|---|---|
| 捷徑學習、記憶場景 | **很強** | 訓練 probe 100%，新場景明顯下降，且有固定箱位偏好 | 同場景換色、遮掉背景及積木，測預測變化 |
| 獨立佈局與組合多樣性不足 | **強** | paired 只有 100 個獨立佈局，影片幀高度重複 | 使用相同 frozen features，比較 25、50、100、300 個佈局的 learning curve |
| 缺乏配對關係的歸納偏置 | **強，但間接** | Transformer 可以比較區域，卻未被要求對不同物件共用同一套比較規則 | 相同特徵比較普通 MLP 與共享相似度 matching head |
| 動作監督稀疏 | **中強** | 大部分動作只靠 state 即可預測，但 aux2 沒能解決 | 僅訓練初始影像到目標排列的分類器 |
| ResNet18 表徵不適合 | **中，尚未排除** | ImageNet 分類特徵未必保留細粒度顏色與位置 | 六個物件分別做六色分類 probe |
| token 空間解析度不夠 | **中** | stride 32，積木可能只佔少數 token，且感受野更大 | 比較 layer2、layer3、layer4 的 ROI probe |
| BC 的 causal confusion | **中** | 分岔後 state 和既有運動方向能直接透露目的地 | 固定 state、改變影像顏色，觀察分岔前預測 chunk |
| 相機配置、遮擋 | **中低** | 初期前視角資訊充足，但夾起後可能被遮擋 | 比較 frame 15、close 前、close+80 的辨色能力 |
| 訓練步數不足 | **低** | cs 100k 到 500k 泛化幾乎沒變 | 現有實驗已提供相當充分的反證 |
| CVAE latent 偷看答案 | **低** | posterior collapse，z=0 與 z=mu 接近 | 已有實驗基本排除 |
| 控制能力不足 | **很低** | CST 完美成功 | 已有實驗基本排除 |

### 我特別重視以下四點。

### A. 727,500 幀不等於 727,500 筆配對資料

六色選三色，若積木與箱子的順序都考慮進來，可能的顏色配置有：

\[
\binom63 \times 3! \times 3! = 720
\]

你們保留四種三色組合，因此訓練分布有：

\[
16\times 6\times 6=576
\]

種可能的離散配置，尚未計算位置與光照。

300 集根本不可能完整覆蓋 576 種配置。paired 又只有 100 個固定的積木位置、顏色與光照組合。

真正的同色比較規則非常簡單，但讓一個通用神經網路從有限資料中自行發現這條規則，可能非常困難。

這是典型的**規則簡單，但學習規則所需的歸納偏置不足**。

### B. Latin square 解決了一部分捷徑，仍留下其他捷徑

paired 確實破壞了這條映射：

> 場景 A → 箱子 1

但仍然可以學成：

> 場景 A + 左邊箱子的顏色 → 箱子 1/2/3

因為每個場景只有三種循環排列，模型只需辨識場景，再看其中一個箱子的顏色，就能區分三個版本，完全不需要比較積木與箱子。

這也能解釋為什麼：

- csp 比 cs 有更多顏色相關訊號。
- aux2 可以訓練到 100%。
- 換新場景後仍然失敗。

因此，**反事實換箱色證明 csp 對箱色敏感，尚未證明它在執行同色配對。**

我會再增加一個非常有辨識力的測試：固定箱色，只交換 bridge 和 cylinder 的顏色。若模型真正做配對，兩者的目的地也應交換。

### C. aux2 的失敗，降低了「純粹因為監督太弱」的可能性

原本的 ACT 確實存在監督稀疏問題。

不過 chunk 100 會讓分岔前接近 100 幀的觀測也收到部分未來動作訊號，因此有效監督範圍比單純計算分岔幀數稍大。

更重要的是，aux2 已經直接提供正確箱子的 cross-entropy supervision，且訓練正確率接近 100%。

這說明：

> 即使直接告訴模型正確答案，它仍然能找到無法泛化的方法來完成訓練。

所以我現在會把**資料多樣性、表徵與關係歸納偏置**排在單純 loss 稀疏之前。

### D. triangle 98% 不應視為配對成功

如果前兩個積木已經放進不同的箱子，最後一個積木只需要辨識剩下的空箱。

這會形成一個很有意思的難度階梯。

| 積木 | 可以利用的資訊 | 不辨色時的條件基準 |
|---|---|---:|
| bridge | 尚未放置任何積木 | 33% |
| cylinder | 已知第一個正確目的地，且能排除該箱 | 50% |
| triangle | 已知前兩個正確目的地 | 100% |

因此我會把 **bridge 當作最重要的主要辨色指標**。

另外，§12.15 的 probe 包含 close+140，而軌跡約在 +130 開始分岔，可能已有少量動作資訊洩漏。正在進行的純分岔前 fair probe 比原始 55% 更有解釋力。

---

# 2. 換 DINOv2、SigLIP 有沒有用？

## 我的答案是有可能，而且值得測，但效果取決於瓶頸在哪一層。

需要區分兩個問題：

1. 能否提取乾淨、容易泛化的物件顏色特徵？
2. 能否利用這些特徵比較兩個物件？

更好的 backbone 有機會同時改善兩者，但沒有保證。

| Backbone | 可能優勢 | 潛在問題 | 我的優先度 |
|---|---|---|---|
| ResNet18 | CNN 局部特徵、成本低 | 深層特徵可能混合背景、弱化顏色 | 基準 |
| DINOv2-S | 空間特徵好、物件區域較容易分離 | 自監督特徵未必保留精確色相 | **第一個測** |
| SigLIP-B | 語義與顏色概念可能較強 | 知道有哪些顏色，不保證知道顏色屬於哪個物件 | 第二個測 |
| ResNet18 中間層 | 保留更多空間與低階特徵 | 缺乏高階物件辨識能力 | **成本最低，值得補測** |

[DINOv2: Learning Robust Visual Features without Supervision（2023）](https://arxiv.org/abs/2304.07193) 的優勢尤其在 dense visual features。這對你們可能有用，因為積木、箱子和背景若能在特徵空間中更容易分離，就能降低後續配對的難度。

但我不同意一個比較強的說法：「預訓練特徵只懂顏色，完全不懂配對。」

ViT 的每個 patch token 經過多層 self-attention，已經可能包含其他區域的資訊。好的預訓練表徵確實可能讓關係問題更容易被簡單 head 解出。

## 2.1 相關文獻怎麼說？

| 論文 | 對你們的啟示 |
|---|---|
| [Where are we in the search for an Artificial Visual Cortex for Embodied Intelligence?（2023，VC-1）](https://arxiv.org/abs/2303.18240) | 比較多種 embodied AI 視覺表徵，效果依下游任務而異，沒有單一表徵全面勝出。 |
| [Theia: Distilling Diverse Vision Foundation Models for Robot Learning（2024）](https://arxiv.org/abs/2407.20179) | 直接比較 DINOv2、R3M、MVP、VC-1 等用於 robot learning 的效果。DINOv2 並未全面領先，直接拼接多種強特徵也可能更差。 |
| [OpenVLA: An Open-Source Vision-Language-Action Model（2024）](https://arxiv.org/abs/2406.09246) | 使用 DINOv2 與 SigLIP 融合特徵，證明兩者適合機器人操作。但它還有大規模機器人資料與語言模型，不能直接推論到 300 集 ACT。 |
| [VIOLA: Imitation Learning for Vision-Based Manipulation with Object Proposal Priors（2022）](https://arxiv.org/abs/2210.11339) | 用物件區域作為操作策略的輸入單位，支持加入 object-centric 視覺先驗來改善操作學習。 |
| [CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning（2017）](https://arxiv.org/abs/1612.06890) | 將顏色、形狀、屬性比較與新組合泛化拆開評估。與你們的問題高度相似。 |
| [Shortcut Learning in Deep Neural Networks（2020）](https://arxiv.org/abs/2004.07780) | 模型能使用在訓練分布有效、換環境後失效的特徵完成任務。 |
| [Causal Confusion in Imitation Learning（2019）](https://arxiv.org/abs/1905.11979) | BC 可能學到與動作相關但不具正確因果作用的觀測特徵，造成部署失敗。 |
| [Keyframe-Focused Visual Imitation Learning（2021）](https://proceedings.mlr.press/v139/wen21d.html) | 動作具有高度時間相關性時，少數真正需要觀察環境的決策幀特別重要。支持你們嘗試關鍵幀加權的動機。 |
| [Color Equivariant Convolutional Networks（2023）](https://arxiv.org/abs/2310.19368) | 顏色變換的對稱性可直接編入模型，有助顏色泛化。與你們提出的顏色排列增強概念相關，但沒有直接驗證此 ACT 任務。 |

這些文獻中，**我認為 VIOLA、CLEVR 和 Theia 對你們下一步實驗的參考價值最高。**

## 2.2 對正在跑的 tower_probe.py 的審查

我看過程式，整體方向合理，但有三個重要限制。

### 限制一：global average pooling 的 linear probe 對這個任務先天不利

假設影像中有紅、藍、綠三個積木，以及紅、藍、綠三個箱子。

交換箱子的顏色後，整張圖仍然包含相同的顏色集合與近似的顏色比例。

程式中的：

```python
self.out(self.norm(x.mean(1)))
```

會弱化本來最需要的空間對應資訊。

因此 linear probe 接近亂猜，不能證明 backbone 不會辨色。ViT token 可能保留上下文與位置，所以也不能說它理論上一定失敗。

**我會更重視 attention head，最好再加 ROI probe。**

### 限制二：early stopping 應該依 layout 分組

現在是隨機抽 10% episode。

paired 的同一個 layout 有三集，很容易同時出現在 training 和 validation，讓 early stopping 偏好記憶佈局的模型。

應使用 `episode_id // 3` 分組切分 paired 資料。

獨立的 `sorting_val` 仍然有效，這個問題主要影響模型選擇。

### 限制三：目前測試混合了辨色與配對能力

我建議追加以下三層 probe，尤其是第一層。

| Probe | 輸入與任務 | 要回答的問題 |
|---|---|---|
| P1 局部辨色 | 每個積木、箱子的 ROI feature → 六色分類 | backbone 有沒有保留顏色？ |
| P2 屬性配對 | 六個 ROI feature → 共享 similarity → 目標箱子 | 表徵是否容易做同色配對？ |
| P3 全圖配對 | 現有 attention head → 六類排列 | 能否自行定位物件並完成配對？ |

ROI 可以先用模擬器真值投影取得，作為診斷上限，部署時才要求純影像定位。

結果解讀會非常清楚：

| 結果 | 推論 |
|---|---|
| ResNet P1 很差、DINO P1 很好 | 值得換 tower |
| 兩者 P1 都很好，P2 很好，P3 很差 | 主要缺乏物件定位或關係歸納偏置 |
| P1 很好，P2、P3 都很差 | 顏色可辨識，但表徵不容易直接比較，需共享顏色投影 |
| DINO P3 顯著勝出 | 有理由投入 DINO-ACT |
| P3 很好，ACT rollout 仍差 | 問題更可能出在 action supervision、decoder 使用或時序 |

我會以 bridge 至少提升 **15–20 個百分點**、完整排列準確率同步提升、在較大的獨立測試集也成立，作為值得投入完整重訓的工程門檻。這是決策建議，並非文獻提供的標準。

---

# 3. 剩下六天，最值得嘗試的兩個方法

## 方法一：保持配對關係的顏色排列增強

**如果必須維持原始 ACT 架構，我最推薦這個。**

這個任務有一個很強的數學對稱性。

對任意六色排列 \(\sigma\)：

\[
c_{\text{block}}=c_{\text{bin}}
\iff
\sigma(c_{\text{block}})=\sigma(c_{\text{bin}})
\]

因此，對所有積木與箱子做一致的顏色置換後，正確動作完全不變。

例如：

| 物件 | 原本 | 增強後 |
|---|---|---|
| bridge | 紅 | 藍 |
| cylinder | 綠 | 黃 |
| triangle | 藍 | 紫 |
| 箱子 1 | 綠 | 黃 |
| 箱子 2 | 藍 | 紫 |
| 箱子 3 | 紅 | 藍 |
| 正確目的地 | 3、1、2 | 3、1、2 |

**重要修正：不需要更換 action label，也不需要更換目標箱子標籤。** 只有直接使用物件顏色的標籤才需要同步轉換。

### 為什麼特別適合 paired？

每個固定場景只要隨機更換整套顏色，依賴「場景 ID + 某一箱絕對顏色」的捷徑就會失效。

對一個有三個不同顏色的畫面，理論上可產生：

\[
6P3=120
\]

種不同的顏色指派。

如果嚴格維持原本 16 組訓練三色集合，仍然有：

\[
16\times 3!=96
\]

種可能的指派。

這些樣本不會增加幾何佈局數，也不會增加單一軌跡的正確目的地種類，但可以大幅減少絕對顏色與場景身分之間的偶然關聯。

### 實作建議

- 優先使用 `sorting_paired_v1`。
- 每次取樣時，在訓練允許的 16 組三色集合中抽一組，隨機排列。
- 同一筆樣本的 front、wrist 必須使用相同映射。
- 利用既有辨色器或物件 mask 替換色相，盡量保留明暗、陰影與材質。
- 保留約 20% 原圖，降低合成影像與真實 rollout 的落差。
- ACT 架構和其他訓練參數先不變，方便比較。

**不能讓增強產生原本 heldout 的四種三色組合**，否則 compositional generalization 的評估定義就改變了。

另外，普通 hue jitter 與這個方法也有差異。兩相機及所有物件若使用一致且不造成顏色混疊的色相變換，理論上仍可保留同色關係。真正有風險的是各自獨立變換、顏色失真，或 saturation 過低。

### 預期效果與風險

- 工程成本低到中。
- 仍然是原始 image-to-action ACT。
- 有機會大幅改善，但缺乏足夠證據預測具體成功率。
- 最大風險是錯誤的換色 mask，以及模型仍然依賴位置、形狀或局部材質捷徑。

**我會先在現有 tower probe 上驗證顏色增強，確認有效再跑 300k。**

---

## 方法二：可學習的 Object-centric Matching + ACT

**如果目標是最大化成功機率，我更看好這個。**

利用目前已經成功的 CST。

```text
                 Front RGB
                     │
             Learnable CNN
                     │
          六個物件的局部特徵
           ┌─────────┴─────────┐
       3 個積木             3 個箱子
           └─────────┬─────────┘
             Shared projection
                     │
              3 × 3 similarity
                     │
             Soft assignment
                     │
              9 維目標向量
                     │
                CST / ACT
                     │
               Action chunk
```

核心是讓每對積木與箱子共用相同的比較函數。

\[
s_{ij}=
\frac{g(z_i)^\top g(b_j)}
{\|g(z_i)\|\|g(b_j)\|}
\]

\[
p_{ij}=\operatorname{softmax}_j(s_{ij}/\tau)
\]

這提供非常強的歸納偏置。模型只要學會如何判斷顏色相同，就可以把這個能力用在九個配對上。

每個場景直接產生三個正配對與六個負配對。也可以額外用已有的物件顏色標籤訓練共享六色分類器。

### 為什麼它比 aux2 更有希望？

aux2：

```text
全場景特徵 → MLP → 箱子答案
```

仍然可以透過整個場景記憶直接輸出答案，而且部署時答案頭被丟棄。

Matching：

```text
物件 A 特徵、物件 B 特徵 → 共用比較器 → 目標向量 → 動作
```

限制了可利用的捷徑，並且強制控制策略使用配對結果。

### 在現有條件下的最低成本版本

1. 利用初始前視角，避免操作期間遮擋。
2. 箱子使用固定 ROI，積木依實際隨機位置範圍使用 ROI 或 learned attention。
3. 使用小型 CNN 或現有 frozen features 做 matching。
4. 先凍結 CST，將預測的九維目標向量送入 CST。
5. 離線驗證成功後，才考慮透過 action loss 聯合微調。

如果只是分開訓練 matching 與 CST，報告應稱為 **learned modular policy**。若使用可微分的 soft assignment，並透過 action loss 聯合訓練，才適合稱為 end-to-end、具有結構化中間表徵的 ACT。

這點在報告上要誠實區分。

### 預期效果與風險

- 成功上限有 CST、Visual-CST 的結果支持。
- 初始影像即可預測完整目標，不必靠分岔時刻重新辨色。
- 可利用現有 checkpoint，可能省下完整從頭訓練成本。
- 主要風險是積木定位、soft assignment 與 CST 訓練時 one-hot 的分布差異。

若我是你們，我會把它視為最有希望接近 Visual-CST 表現的學習式方案，但目前無法保證成功率。

---

## 3.1 我的六天資源分配

| 日期 | 優先工作 |
|---|---|
| 12/16 | 完成 tower probe，補逐物件辨色與 matching probe |
| 12/17 | 小規模驗證顏色排列增強、確認 heldout 不洩漏 |
| 12/18 | 若離線結果支持，跑一次完整增強 ACT 訓練 |
| 12/19 | rollout、反事實測試、新 seed 評估 |
| 12/20 | 有餘力才測 learned matching + CST |
| 12/21 | 凍結實驗，完成報告與重現性檢查 |
| 12/22 | 提交 |

不過我也注意到 §12.19 已經決定 12/17 後停止新增實驗。**如果仍維持這個決定，我只建議補完便宜的離線診斷，不建議為了換 tower 打亂報告時程。**

目前的負結果已經足以形成很完整的研究故事。

---

# 4. 報告應該怎麼描述？

我會把核心研究問題定義為：

> **Can end-to-end imitation learning acquire a compositional color-matching rule from action demonstrations alone?**

中文：

> 端到端模仿學習能否僅從動作示範中，學得可以泛化到新場景與新顏色組合的同色配對規則？

## 建議的實驗敘事

| 實驗 | 要驗證的問題 | 結果與解釋 |
|---|---|---|
| ACT-CS | 標準 BC 能否學會顏色分類？ | seen 24%，表現有限 |
| ACT-CSP | 平衡同一場景的不同目的地是否有幫助？ | seen 34%，出現部分顏色相關訊號，但相對 CS 的改善未達顯著 |
| Counterfactual | 改變箱色會改變行為嗎？ | 52% 積木正確，僅 2/20 場景三個版本全成功 |
| Feature probe | encoder 是否包含目標資訊？ | 部分可讀出，泛化有限 |
| Auxiliary supervision | 直接監督目標能否解決？ | 訓練 100%，rollout 未改善 |
| Oracle CST | 給正確目的地能否完成控制？ | 100% |
| Visual-CST | 純影像是否足以解決任務？ | 92% / 86% |

## 可以直接放進報告的英文段落

> Our results suggest that the primary challenge lies in learning a generalizable correspondence between block and bin colors from limited demonstrations. Although the end-to-end ACT policy exhibited statistically significant sensitivity to color assignments on seen combinations, its behavior remained inconsistent under counterfactual changes to bin colors.
>
> Paired demonstrations and auxiliary target supervision provided additional learning signals, yet substantial train–validation gaps persisted. These findings are consistent with shortcut learning and insufficient relational generalization. Oracle target conditioning achieved perfect task success, while a modular visual matching system achieved 92% and 86% success on seen and held-out color combinations, respectively.
>
> These results motivate structured visual representations, symmetry-preserving data augmentation, and explicit object-level matching as promising directions for improving sample efficiency in visuomotor imitation learning.

### 有四個結論不要過度宣稱

- 不要寫「ACT 完全沒學到顏色」。反事實測試已證明存在部分顏色敏感性。
- 不要寫「已證明 ResNet18 足以辨色」。目前缺少直接的逐物件辨色 probe。
- 不要寫「已證明 causal confusion 是根本原因」。現有證據與它一致，仍可能有其他解釋。
- 不要把 heldout 稱為 unseen colors。正確名稱是 **unseen combinations of familiar colors**。

統計上，反事實測試應以 20 個獨立場景為抽樣單位，避免把 180 個相互關聯的積木當成獨立樣本。seen 的 permutation \(p=0.0014\) 支持選擇與答案有關，不能直接證明 csp 顯著優於 cs。

---

## 最後，我的研究判斷

你們目前最有價值的發現是：

**機械手臂已經能完美執行指定的放置動作，原始影像也足以提供正確目標，但端到端行為克隆在有限的獨立場景下，仍難以自行學得穩定、可泛化的視覺配對規則。即使加入直接目標監督，這個問題仍然存在。**

這比單純比較 ResNet18 和 DINOv2 的成功率更有研究價值。

如果只能再做一個診斷，我選 **逐物件顏色 probe + 共享 matching head**。

如果只能再跑一次原始 ACT，我選 **paired + 保持同色關係的顏色排列增強**。

如果允許修改架構，我選 **learned object-centric matching + 現有 CST**。