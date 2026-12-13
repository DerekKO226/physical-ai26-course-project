# 重現 ACT-Jackson

## 只核對結果

在 repo 根目錄用 Python 3.10 以上執行，無需額外套件。

```bash
python experiments/act/verify.py
```

[early.csv](results/early.csv) 有 190 行早期回歸紀錄。[episodes.csv](results/episodes.csv) 有 1,540 行 v6 評測，含選模、公開組及壓力測試。同一條件可以由多個版本重跑，總行數不能當成獨立場景數。episode 從 0 起算。case_id 取起始因素與指令的排序 JSON 之 SHA-256 前 24 個十六進位字元，連同 seed 配對。核對程式會重算各版本成功數、時間與配對統計，並和封存的 JSON 比較。

## 重跑實驗的先決條件

實驗用 RTX 4080 16 GB。Windows 原生 Isaac Sim 5.1 負責收集和 rollout，WSL Ubuntu 22.04 的 CUDA 環境執行 LeRobot 0.4.4 訓練。以下是這台機器的執行方式，需先準備好相應環境。課程通用安裝見 [Getting Started](../../docs/getting_started.md)。[Hugging Face 公開模型庫](https://huggingface.co/Mumi5487/toy-blocks-act-avg003) 提供 avg003 權重、推論設定及前後處理器。原始示範資料與其他版本的權重未公開。

Windows 請使用 PowerShell 7。評估腳本會核對原始檔 SHA-256，請在新的目錄以 LF 換行簽出。Windows 和 WSL 共用同一份 repo。各段指令皆從 repo 根目錄執行。

```powershell
git clone -c core.autocrlf=false --branch ACT-Jackson https://github.com/DerekKO226/physical-ai26-course-project.git
cd physical-ai26-course-project
git submodule update --init dependencies/IsaacLab
$p = 'experiments/act'
$env:ACT_RUNTIME = 'D:\your-runtime'  # 改成已安裝執行環境的父目錄
& "$p/prepare.ps1"
```

[environment.ps1](environment.ps1) 從 ACT_RUNTIME 讀取 `isaacsim-win/python.bat`、`sim-python-win` 和 `sim-python-win-compat` 兩個 Python 套件目錄。若依賴已裝進自己的 Isaac Sim 環境，可依本機配置調整這些路徑。請先完成 Isaac Sim 首次啟動與授權流程。[prepare.ps1](prepare.ps1) 只需跑一次，會從 origin 擷取固定的 ACT-Eric 版本，在忽略的 source 目錄展開模擬器與兩個入口，並連結本 repo 的資產。公開評估檔仍來自課程 main 的 c167fd0。

## 下載 avg003 直接評估

完成上方環境準備後，在 repo 根目錄使用已安裝 huggingface_hub 的環境。以下指令固定到本次公開且核對過的版本。請使用全新的下載目錄，保留所有處理器檔案。

```bash
hf download Mumi5487/toy-blocks-act-avg003 --revision 6461bed8bf029bd2e8ce83febc0836b60d887e40 --local-dir experiments/act/avg003/pretrained_model
```

在 Windows PowerShell 執行以下指令即可跑公開組 4 × 50 回合，無需重錄或訓練。

```powershell
$weights = 'experiments/act/avg003/pretrained_model/model.safetensors'
if ((Get-FileHash $weights -Algorithm SHA256).Hash -ne '6723F742276FDCA267B613B22012EC9E2C2EA03F837F3914D7A28EB5E5590B33') { throw 'Unexpected avg003 weights' }
& "experiments/act/evaluate.ps1" -Variant avg003 -Phase test
```

## 重新收集及訓練

Windows 執行 `& "$p/collect.ps1"`。腳本按成功數補齊 200 筆。下列指令在 WSL 的訓練環境執行，需 Python 3.11 以上、PyTorch CUDA、LeRobot ACT、PyAV、PyArrow 和課程的一般環境依賴。

```bash
p=experiments/act
python "$p/train.py"
python "$p/compare.py" build
python scripts/store.py ingest --dataset "$p/datasets/local-validation/toyblocks-v6-200"
python scripts/store.py verify --store stores/toyblocks-v6-200 --spec "$p"/specs/*.ttl
```

[train.py](train.py) 核對每筆長度、初始擺位和幀數後合併，再從頭訓練至 200k。每 10k 儲存一次，請預留權重及 optimizer 的空間。[compare.py](compare.py) 在合併前檢查正規化統計、張量和步數。權重平均只在匯出時執行一次。

## 開發組與公開組

Windows 執行以下指令。只取得 avg003 權重時，僅執行最後的 avg003 測試指令。

```powershell
$p = 'experiments/act'
foreach ($m in 'te01','avg01','avg003') {
    & "$p/evaluate.ps1" -Variant $m -Phase development
}
& "$p/evaluate.ps1" -Variant te01 -Phase test
& "$p/evaluate.ps1" -Variant avg003 -Phase test
```

重現本次選模時，開發組結束後先在 WSL 執行 `python experiments/act/compare.py select`，再測選中的版本，最後執行 `python experiments/act/compare.py compare`。若重訓選出 avg01，請將上述 avg003 改成 avg01。隨機物理和渲染可能造成差異。

## 補訓與壓力測試

1. 在 WSL 執行 `python experiments/act/stress_tasks.py` 產生獨立評估檔。Windows 使用 `& "$p/evaluate.ps1" -Variant avg003 -Phase development -Condition outer`，並以同一方式比較 te01 的 wide、outer、dim 三組。
2. Windows 執行 `& "$p/extra.ps1"`，再於 WSL 執行 `python experiments/act/replay.py`。需要原始 200k 訓練狀態及 avg003。補錄成功數可能變動，原實驗為 29 筆。若要重做補錄資料驗證，沿用前述 ingest 和 verify，將資料路徑改成 `experiments/act/repair/datasets/local-validation/v6-edges`，store 改成 `stores/v6-edges`。
3. Windows 執行下列測試。確認組和開發組的 seed 見 [plan.json](robustness/plan.json)，角落組見 [corner-short.json](robustness/corner-short.json)。

```powershell
foreach ($m in 'edges','late') {
    & "$p/evaluate.ps1" -Variant $m -Phase development -Condition outer
    & "$p/evaluate.ps1" -Variant $m -Phase test
}
foreach ($m in 'avg003','edges') {
    foreach ($c in 'public','wide','outer','dim') {
        & "$p/evaluate.ps1" -Variant $m -Phase confirmation -Condition $c
    }
    foreach ($c in 'left','right') {
        & "$p/evaluate.ps1" -Variant $m -Phase focused -Condition $c
    }
}
& "$p/evaluate.ps1" -Variant late -Phase confirmation -Condition outer
```

重跑輸出按版本與 seed 存在 test、development 或 robustness 子目錄。已有 rollout.jsonl 時腳本會重讀該紀錄。更換權重或重新抽樣請使用新的實驗目錄。results 內的封存結果不會被重跑命令覆寫。
