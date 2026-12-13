# Toy Blocks Collection · ACT-Jackson

**Entry Level 在課程公開環境完成 200/200 回合。** 本分支以 [ACT-Eric 的 v6 示範策略](https://github.com/DerekKO226/physical-ai26-course-project/tree/94cb8b11c73985acafd9d5f3c70f0e379c23ff8b) 為起點，重新錄製 200 筆示範、從頭訓練 ACT 20 萬步，再比較權重平均、時間集成與失敗區域補錄。

[下載 avg003 模型](https://huggingface.co/Mumi5487/toy-blocks-act-avg003) · [完整實驗與重現步驟](../experiments/act/README.md) · [逐回合結果](../experiments/act/results/episodes.csv) · [原課程 README](../README.md)

| 版本 | 公開環境 | 成功時間中位數 | ±6.5 cm 新種子測試 |
|---|---:|---:|---:|
| te01 · 20 萬步基準 | 200/200 | 34.82 秒 | 未測 |
| **avg003 · 主模型** | **200/200** | **34.49 秒** | 35/40 |
| edges · 角落補訓 | 199/200 | 34.47 秒 | **39/40** |
| late · 後期權重平均 | 197/200 | 34.45 秒 | 38/40 |

**選模依據**　先比較三塊積木在 60 秒內全部入箱的成功率，再比較完成時間。公開環境以 4 個種子各跑 50 回合。同為滿分的兩版中，有 100 個場景的起始條件能完全配對，avg003 在其中 88 個較快。擴大擺放範圍後，edges 在 40 個配對場景救回 5 場、退步 1 場，因此另外保留作為泛化研究用模型。

**快速核對**　在 repo 根目錄執行 `python experiments/act/verify.py`，不需要 GPU 或模擬器。分支包含程式、設定與去除本機路徑的實驗結果。avg003 權重與前後處理器已公開，原始影像資料保留在本機。以上為本機評測，未包含助教的隱藏測試。
