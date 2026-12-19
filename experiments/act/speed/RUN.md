# 核對與重跑 m1360

## 只下載模型進行推論

**[下載 m1360 模型權重與前後處理器（Hugging Face）](https://huggingface.co/Mumi5487/toy-blocks-act-m1360)** · [#43 版本檔案](https://huggingface.co/Mumi5487/toy-blocks-act-m1360/tree/0bba18aff952e3b4afdcf676dc7e5c36ec70a15e)

使用 Hugging Face CLI 下載與 Public #43 提交包一致的六個推論檔。請保留兩個處理器的設定與正規化資料，將整個目錄作為 LeRobot ACT checkpoint。這是 229 筆示範的 m1360，沒有包含 optimizer 或訓練資料。

```bash
hf download Mumi5487/toy-blocks-act-m1360 --revision 0bba18aff952e3b4afdcf676dc7e5c36ec70a15e --local-dir experiments/act/speed/m1360/pretrained_model --include "*.json" "*.safetensors"
```

若已下載到此路徑，請跳過同名模型的訓練與匯出，直接依下方本機評測步驟執行。要從頭重現時請使用另一個乾淨工作目錄。

## 直接核對報告數字

在 repo 根目錄執行，僅需 Python 3.10+ 標準函式庫。

```bash
python experiments/act/speed/verify.py
```

[episodes.csv](episodes.csv) 含 1,378 行本機 rollout 紀錄。stage 代表測試階段，model 代表權重及推論設定，episode 從 0 起算。scene_sha256 由評測檔 SHA-256、reset 重繪次數、初始因素與指令的排序 JSON 產生。steps 為成功步數，失敗留空。batch_wall_s 只在同一批第一行記錄一次。配對使用條件、種子與場景雜湊。官方成績另見 [README](README.md)，不包含在 CSV。

## 重新訓練

沿用[原分支環境與收錄步驟](../RUN.md)，Windows 原生 Isaac Sim 5.1 負責收錄及模擬，WSL 的 LeRobot 0.4.4 負責訓練。從 repo 根目錄執行，保留 LF 換行。先完成 v6 的 200 筆收錄、訓練至 200k 和原分支的 extra.ps1。需要完整的 `experiments/act/train/checkpoints/200000`，包含 optimizer、訓練狀態和 train_config.json。公開的 avg003 推論檔無法代替它。原資料集、模型及 optimizer 不在 Git 中。若已跑過 replay.py 並有 229 筆資料，可跳過以下 prepare。

```bash
# WSL，啟用原訓練環境
p=experiments/act
PYTHONPATH="$p" python -c 'from replay import prepare; prepare()'
python "$p/speed/train_speed.py" --data edges --rate 1.36 --extra 8000 --name fast1360
python "$p/speed/average.py" fast1360
python "$p/stress_tasks.py"
```

輸出為 `experiments/act/speed/m1360/pretrained_model`。mean678 使用同一個起點，將倍率改為 1.20，兩個 fast1360 參數都改成 fast1200。產生的模型名稱為 mean678。輸出目錄必須為新路徑。收錄成功數若與原實驗不同，應核對示範數及資料覆蓋，程式會阻止不符數量的訓練。

## 本機評測

PowerShell 7 先設定原環境的 ACT_RUNTIME。公開腳本沿用課程檔，壓力測試另存於 robustness。四個平行環境、step_hz 0、每次 reset 重繪 5 次。使用獨立 PowerShell 程序執行，避免切換呼叫端工作目錄。

```powershell
$p = (Resolve-Path experiments/act/speed).Path
pwsh -NoProfile -File "$p/evaluate.ps1" -Model "$p/m1360/pretrained_model" -Tag demo-m1360 -Condition public -Seed 92004013 -Rounds 4
# 選用，按 CSV 重跑完整測試階段
pwsh -NoProfile -File "$p/rerun.ps1" -Stage blind -Model m1360
```

每批結果在 speed/runs 下。重現各組時使用獨立 Tag。重新訓練、模擬器渲染及硬體負載可能造成差異。盲測的 seeds 已公開，後續選模請另留新種子。

## 選用實驗：fix19

先保留 229 筆資料。依序在 Windows 執行 `pwsh -NoProfile -File experiments/act/speed/recovery19/collect.ps1`，然後在 WSL 執行以下步驟。收錄腳本只改訓練時的隨機範圍。

```bash
p=experiments/act/speed
python "$p/recovery19/merge.py"
python "$p/train_speed.py" --data repair265 --rate 1.36 --extra 8000 --name trainfix19
python "$p/average.py" trainfix19
```

用 rerun.ps1 分別指定 `-Stage fresh -Model fix19` 與 `-Stage fresh -Model m1360` 可重跑新種子對照。series 僅有 fix19。原實驗的 model.safetensors SHA-256 如下，供辨識已存檔的權重，重訓無法保證位元一致。

| 版本 | SHA-256 |
|---|---|
| m1360 | `faad9def1844159dfe8a1e73d4984a8961dcd77b40e0fe092b7e659f7edc9770` |
| fix19 | `1025b7efdb0264d926ff126c5dd984c10a59cf61cb61df6aad8f78c167543655` |
