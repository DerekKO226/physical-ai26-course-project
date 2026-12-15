# SmolVLA｜Toy Blocks Collection

[下載 SmolVLA v7 權重](https://huggingface.co/daniel1688/smolvla-toyblocks-v7)

**最終成績為 83/100（83%）。** 在 Isaac Lab 模擬環境中，Franka Panda 必須依照文字指令，在 60 秒內將綠色橋形、藍色圓柱形及紅色三角形積木全部放入收納盒。只放入一或兩塊仍算失敗。

本分支使用 **SmolVLA**，以 ACT v6 示範軌跡微調，並在推論時平均時間上重疊的動作預測。兩組測試使用同一份模型權重，沒有替換官方隨機產生的指令。

[最終架構](#最終架構) · [訓練資料與設定](#訓練資料與設定) · [重現實驗](#重現實驗) · [課程原始說明](COURSE_README.md)

## 最終評估結果

| Seed | 物件名稱指令 | 顏色指令 | 成功回合 | 成功率 |
| --- | ---: | ---: | ---: | ---: |
| `42` | 24/24 | 19/26 | 43/50 | 86% |
| `20261214` | 26/27 | 14/23 | 40/50 | 80% |
| **合計** | **50/51** | **33/49** | **83/100** | **83%** |

**主要限制是顏色指令。** 名稱指令（如 `bridge`）成功率為 98.0%，顏色指令（如 `green object`）為 67.3%。17 次失敗中有 16 次使用顏色指令。兩組指令遇到的積木布局不同，目前無法單獨歸因於用詞。

> 舊版模擬器曾測得 50/50，該成績已由上表取代。最終評估採用 [課程修正版 `60e3e6e`](https://github.com/HCIS-Lab/physical-ai26-course-project/commit/60e3e6ec4c347115e1da25fcbc75410c79f1bafd)，手臂與夾爪阻尼統一為 10，重設後重新渲染 5 次，並以 seed 和回合編號決定初始條件。

每組使用單一環境跑滿 50 回合，沿用[官方成功判定](eval/toy_blocks_collection_eval.py)。第二組 seed 在模型和推論設定固定後才選定。100 組初始布局均不同，與訓練示範首幀比對時，沒有任何一組的三塊積木平面位置都相差 1 mm 以內。這項檢查仍無法排除過擬合，也無法預測私榜成績。

## 最終架構

```mermaid
flowchart TD
    A["前方與腕部 RGB 影像<br/>每路 640 × 480"] --> V["SmolVLM2 視覺語言骨幹<br/>使用 16 層，凍結權重"]
    B["本回合文字指令<br/>物件名稱或顏色"] --> V
    C["9 維關節位置<br/>7 個手臂關節與 2 個夾指"] --> S["狀態正規化與投影"]
    V --> P["SmolVLA 動作專家<br/>Flow Matching，10 步取樣"]
    S --> P
    P --> Q["預測未來 50 步<br/>每步 8 維動作"]
    Q --> E["每 10 步重新預測<br/>對同一時間點的預測取平均"]
    E --> R["動作反正規化<br/>7 個關節目標與 1 個夾爪指令"]
    R --> F["Franka Panda 執行當前動作"]
    F --> A
    F --> C
```

### 重疊動作如何合併

[推論程式](scripts/rollout.py)使用 `--smolvla_ensemble_stride=10`。例如，第 0 步預測第 0–49 步，第 10 步預測第 10–59 步。執行第 10 步時，控制器會平均這兩次對第 10 步的預測。穩定運作後，每步最多合併 5 個預測，回合重設時清空所有暫存。

模型只接收兩路影像、關節位置和文字指令。物件真實座標僅供模擬器判定與事後分析，未送入模型。兩次最終評估均關閉額外診斷。

## 訓練資料與設定

感謝 Eric Hong 提供 [ACT v6 原始示範資料](https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6/tree/288aa9f868a1099ad164ba37af6ddb2e6f397881)。本實驗使用其狀態機示範，模型從 `lerobot/smolvla_base` 開始微調，沒有使用 ACT 的模型權重。

| 項目 | 最終設定 |
| --- | --- |
| 訓練資料 | 198 條示範，每條 2,275 幀，共 450,450 幀，60 Hz |
| 指令分配 | 按回合編號交替指定名稱與顏色，各 99 條；影像、狀態和動作保持不變 |
| 視覺語言骨幹 | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`，影像等比例縮放並補邊至 512 × 512 |
| 可訓練部分 | 動作專家與狀態投影層 |
| 訓練 | 30,000 steps，batch size 32，約 2.13 個 epoch |
| 學習率 | 前 1,000 步暖身至 1e-4，再以餘弦衰減至 2.5e-6 |
| 推論 | 預測長度 50 步，更新間隔 10 步，重疊預測等權平均 |

[雙指令資料轉換](scripts/smolvla/act6_language.py)保留原始示範的順序，因此指令類別可能與錄製順序相關。[自行蒐集腳本](scripts/smolvla/collect_act6.sh)另提供 ACT v6 參數及雙指令抽樣，試錄資料未用於上表的最終模型。

## 重現實驗

先依[安裝指南](docs/getting_started.md)建立 Linux、NVIDIA GPU、LeRobot 與 Isaac Lab 環境。以下指令從專案根目錄執行。可從 [Hugging Face 下載最終版 v7](https://huggingface.co/daniel1688/smolvla-toyblocks-v7)。若只需要評估，請執行以下指令並直接跳到第 2 步。

```bash
source .venv/bin/activate
hf download daniel1688/smolvla-toyblocks-v7 --local-dir outputs/train/smolvla_toyblocks_act6_dual/checkpoints/last/pretrained_model
```

### 1. 準備資料並訓練

```bash
source .venv/bin/activate
hf download Eric-Hong/toyblocks-collection-act-v6 --repo-type dataset \
  --revision 288aa9f868a1099ad164ba37af6ddb2e6f397881 \
  --local-dir datasets/act6_source
mkdir -p datasets/local
python scripts/smolvla/act6_language.py datasets/act6_source datasets/local/act6_language
CUDA_VISIBLE_DEVICES=0 bash scripts/smolvla/train.sh act6_language act6_dual
```

轉換程式會建立新目錄並以符號連結共用影片，請保留原始資料。已有最終 checkpoint 時可直接執行下一步。

### 2. 執行兩組評估

在新的 shell 啟用模擬環境。若使用共用 GPU，請先確認排程與可用資源。

```bash
source scripts/sim_env.sh
ckpt=outputs/train/smolvla_toyblocks_act6_dual/checkpoints/last/pretrained_model
for seed in 42 20261214; do
  CUDA_VISIBLE_DEVICES=0 python scripts/rollout.py \
    --task=eval/toy_blocks_collection_eval.py \
    --policy_type=lerobot-smolvla --policy_checkpoint_path="$ckpt" \
    --device=cuda --enable_cameras --headless \
    --num_envs=1 --eval_rounds=50 --seed "$seed" \
    --smolvla_ensemble_stride=10
done
```

### 3. 驗證結果

將下方的 `LOG.jsonl` 換成對應回合紀錄，並傳入該次的 seed。程式會核對評估檔雜湊、回合完整性、指令分組成績及訓練布局距離。

```bash
.venv/bin/python scripts/smolvla/audit_act6.py datasets/local/act6_language LOG.jsonl --seed 42
```

[實驗細節與權重 SHA-256](docs/smolvla_act6.md) · [v5 歷史實驗](docs/smolvla_toyblocks.md) · [官方評估指南](docs/rollout.md) · [MIT 授權](LICENSE)
