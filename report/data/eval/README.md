# ACT 權重評測：Toy Blocks Collection（main `60e3e6e`）

評測日期：2026-12-14 至 2026-12-15。

三位組員各自訓練了 ACT 權重，也在自己的分支上報告過成功率。本次在同一份 main 程式、同一批初始場景下重新評估三組權重，並逐場配對比較。

## 結論

- **Jackson 和 Eric 並列第一：** 兩種評估共 250 回合全部成功，在完全相同的場景下沒有任何差異，以現有資料分不出高下。
- **Ashley 明顯落後：** 合計 188/250（75.2%）。她失敗的 62 個場景，另外兩人全部成功，反過來的情況一次也沒有（McNemar exact p < 0.001）。
- **Ashley 的失敗集中在綠色積木（橋形）離機械手臂較遠的時候：** 加難版中，綠色積木比預設位置遠 3–5 cm 的回合有 76% 失敗，其他回合只有 13%。光照和積木間距看不出關聯。

## 評估對象

| | Jackson | Ashley | Eric |
|---|---|---|---|
| Hugging Face repo | `Mumi5487/toy-blocks-act-avg003` | `ashleeeeeyyyyy/toy-act-v2b` | `Eric-Hong/act-toyblocks-entry` |
| 固定 revision | `6461bed8bf02` | `a111eef2c8ce` | `16a9bad14ed4` |
| `model.safetensors` SHA-256 | `6723f742276f…` | `6542f2d0e402…` | `ac4fe4fdcf61…` |
| 推論方式（權重內的 `config.json`） | 每步推論，temporal ensembling 0.003 | 每次推論執行 100 步，不做 ensembling | 每步推論，temporal ensembling 0.01 |
| 組員分支 | `ACT-Jackson` | `toy-blocks-v2` | `ACT-Eric` |
| 自報成績 | 200/200 | 90/90 | 200/200 |

完整的 revision 與 SHA-256 在 [`models.json`](models.json)，每次執行前後都會核對權重的 SHA-256。三組權重都和 `.venv-sim` 一樣使用 LeRobot 0.4.4，輸入輸出符合 `docs/rollout.md` §4，不需轉換。

每個模型都使用自己 `config.json` 的推論設定，沒有加 `--policy_action_horizon`，所以比較的是「權重加推論方式」。

## 為什麼要重新評估

組員的分支分出時，main 還沒有合併 #4（`fix/control-consistency-and-seeding`）。現在的 main 和組員評估時有三點不同：

| 項目 | 組員評估時 | main `60e3e6e` |
|---|---|---|
| 關節 damping | 手臂 4、夾爪 100 | 全部 10，和收資料時一致 |
| reset 後重新渲染 | 各分支自行設定 | 固定 5 次 |
| 初始場景 | 受 `num_envs` 與回合結束順序影響 | 只由 seed 和 episode 編號決定 |

所以自報成績不能直接和這裡的數字比較，三人的自報成績之間也不能互相比較。Eric 的模型頁面也註明，那些數字在 2026-12-14 的修正之後已不再適用。

## 評估條件

- **程式：** main `60e3e6e`，執行時沒有修改任何追蹤中的檔案。
- **指令：** 由 [`run.py`](run.py) 依序對每個 seed 執行三個模型，每次執行相當於：

  ```bash
  python scripts/rollout.py --task=<評估檔> \
    --policy_type=lerobot-act --policy_checkpoint_path=checkpoints/<name> \
    --device=cuda --enable_cameras --headless \
    --num_envs 4 --eval_rounds 50 --seed <seed>
  ```

- **成功判定與時間上限：** 沿用評估檔，三塊積木同時在收納箱內才算成功，每回合上限 60 秒。
- **配對：** 同一個 seed 下，三個模型每個 episode 的積木位置、光照和指令完全相同，積木位置最大差 0.000 mm。
- **統計：** 成功率附 Wilson 95% 信賴區間。兩兩比較用 McNemar exact test，共 3 組比較，以 Bonferroni 校正，p < 0.017 才算有差距。

| | 正式評估 | 加難版 |
|---|---|---|
| 評估檔 | `eval/toy_blocks_collection_eval.py`（公開） | [`toy_blocks_collection_wide_eval.py`](toy_blocks_collection_wide_eval.py) |
| 評估檔 SHA-256 | `e14a0997c2c7…` | `d465aba2bad7…` |
| 積木擺放範圍 | 名目位置 ±3 cm | 名目位置 ±5 cm |
| seeds | 42、31415、27182 | 16180、14142 |
| 每個模型的回合數 | 150 | 100 |

加難版和公開評估檔只差兩處：三塊積木的 x、y 擺放範圍從 ±3 cm 改成 ±5 cm，以及 task id。光照、時間上限和成功判定都相同。三位組員收訓練資料時都使用 ±5 cm，所以加難版仍在他們的訓練範圍內。執行時這個檔案放在 `private_tasks/`，所以加難版 log 的 `eval_file` 欄位寫的是 `private_tasks/toy_blocks_collection_wide_eval.py`；這裡的副本內容相同，SHA-256 一致。

seed 42 是 `rollout.py` 的預設值，其餘四個 seed 都沒有出現在組員的分支中。

## 結果

### 成功率

| 模型 | 正式評估（±3 cm） | 加難版（±5 cm） | 合計 | 95% 信賴區間 |
|---|---:|---:|---:|---:|
| Jackson | 150/150 | 100/100 | 250/250（100%） | 98.5–100% |
| Eric | 150/150 | 100/100 | 250/250（100%） | 98.5–100% |
| Ashley | 119/150（79.3%） | 69/100（69.0%） | 188/250（75.2%） | 69.5–80.1% |

各 seed 的成績：

| 模型 | 42 | 31415 | 27182 | 16180（加難） | 14142（加難） |
|---|---:|---:|---:|---:|---:|
| Jackson | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Eric | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Ashley | 43/50 | 39/50 | 37/50 | 31/50 | 38/50 |

### 配對比較

| 比較 | 正式評估：只有前者成功 / 只有後者成功 | 加難版：只有前者成功 / 只有後者成功 | McNemar p（各評估） |
|---|---:|---:|---:|
| Jackson 對 Ashley | 31 / 0 | 31 / 0 | 9.3e-10 / 9.3e-10 |
| Jackson 對 Eric | 0 / 0 | 0 / 0 | 1 / 1 |
| Ashley 對 Eric | 0 / 31 | 0 / 31 | 9.3e-10 / 9.3e-10 |

Ashley 從正式評估到加難版下降約 10 個百分點，但兩者用的是不同 seed，只能做非配對比較，差距還不夠確定（Fisher exact p = 0.07）。

完整報告（含每個失敗場景的積木位置與光照）：[`report.md`](report.md)（正式評估）、[`report-wide.md`](report-wide.md)（加難版）。

## Ashley 的失敗分析

把 Ashley 250 回合的失敗，逐一對照積木相對名目位置的偏移、積木到機械手臂基座的距離、積木間最小距離與光照，用 AUC（失敗回合的數值大於成功回合的機率，0.5 表示無關）和置換檢定衡量關聯。完整輸出可由 [`analyze_failures.py`](analyze_failures.py) 重現。

| 因素 | 正式評估 AUC（p） | 加難版 AUC（p） |
|---|---:|---:|
| 綠色積木前後位置（+y 為遠離手臂） | 0.68（0.003） | 0.84（0.0002） |
| 綠色積木到基座距離 | 0.66（0.007） | 0.79（0.0002） |
| 藍色積木前後位置 | 0.64（0.019） | 0.49（0.85） |
| 積木間最小距離 | 0.48（0.73） | 0.54（0.55） |
| 光照強度 | 0.43（0.21） | 0.50（0.98） |
| 色溫 | 0.49（0.85） | 0.57（0.26） |

依綠色積木前後偏移分組的失敗數：

| 綠色積木 y 偏移 | −5 至 −3 cm | −3 至 −1 cm | −1 至 +1 cm | +1 至 +3 cm | +3 至 +5 cm |
|---|---:|---:|---:|---:|---:|
| 兩種評估合計 | 1/10 | 9/71 | 9/72 | 21/68 | **22/29** |

- **綠色積木越遠越容易失敗：** 兩種評估都看得到這個趨勢。加難版中偏移超過 +3 cm 的回合失敗 22/29（76%），其餘 9/71（13%），Fisher exact p < 0.001。
- **加難版變難，主要是多了「綠色積木很遠」的場景：** 綠色積木不在那麼遠的回合，失敗率（13%）不比正式評估（21%）高。
- **不是物理上搆不到：** 同樣的場景 Jackson 和 Eric 都成功，比較像 Ashley 的模型沒學好那個區域。是否與訓練資料在該區域較少有關，本次沒有查證。
- **藍色積木的關聯不穩定：** 只在正式評估中出現，加難版完全沒有，而且未通過多重比較校正，比較像巧合。

## 限制

- main 的 rollout log 只記成功或失敗，沒有完成時間，也沒有記是哪一塊積木沒放進箱子。「綠色積木那一步出錯」是從位置關聯推論出來的，沒有直接證據。要確認可以重播失敗場景看影片，例如加難版 seed 16180 的第 3、31、48 回合。
- 渲染和物理有隨機性，單一回合不保證可重現，結論以成功率為準。
- Ashley 在 main 上的 79% 和她自報的 90/90 之間的差距，原因還沒驗證：可能是 damping 等修正，也可能是每次執行 100 步、中途不重新觀察的推論方式比較敏感。
- Eric 的權重在正式評估前沒有在模擬器中做 smoke test；從結果看載入與推論都正常。

## 後續可做

1. **確認 Ashley 下降的原因：** 用 worktree 在 `toy-blocks-v2` 上跑同一批 seed。如果那裡是滿分，就是 main 的修正造成的。
2. **分出 Jackson 和 Eric 的高下：** 需要更嚴格的指標，例如記錄完成時間（需修改 `scripts/rollout.py`），或超出訓練範圍的擺放與光照。

## 重現方式

權重放在 `checkpoints/<name>/`，依 `models.json` 的 repo 與 revision 下載，例如：

```bash
.venv-sim/bin/hf download Mumi5487/toy-blocks-act-avg003 \
  --revision 6461bed8bf029bd2e8ce83febc0836b60d887e40 --local-dir checkpoints/jackson-avg003
```

```bash
# 正式評估（結果寫到 runs/，已完成的組合會跳過）
.venv-sim/bin/python -u evaluations/act_toy_blocks/run.py

# 加難版
.venv-sim/bin/python -u evaluations/act_toy_blocks/run.py \
  --task evaluations/act_toy_blocks/toy_blocks_collection_wide_eval.py \
  --out wide --seeds 16180 14142

# 驗證 log 並產生報告、失敗分析（只需標準函式庫）
python3 evaluations/act_toy_blocks/summarize.py               # report.md
python3 evaluations/act_toy_blocks/summarize.py --runs wide   # report-wide.md
python3 evaluations/act_toy_blocks/analyze_failures.py
```

`run.py` 要求模擬器與 rollout 程式和 main `60e3e6e` 相同：HEAD 只能在這個目錄內和 `60e3e6e` 不同，追蹤中的檔案也不能有未提交的修改。在 RTX 4090 上每次執行（50 回合、4 個平行環境）約 22–28 分鐘，顯存尖峰約 7.5 GB。

## 檔案

| 檔案 | 內容 |
|---|---|
| `models.json` | 三組權重的 repo、revision、SHA-256、本機路徑與自報成績 |
| `run.py` | 依序執行每個 seed × 模型，檢查程式版本與權重雜湊 |
| `summarize.py` | 驗證 log、做配對檢定、產生報告 |
| `analyze_failures.py` | 失敗與場景因素的關聯分析 |
| `toy_blocks_collection_wide_eval.py` | 加難版評估檔（±5 cm） |
| `runs/<model>/seed-<seed>.jsonl` | 正式評估每回合的原始紀錄（初始位置、光照、指令、成敗） |
| `wide/<model>/seed-<seed>.jsonl` | 加難版每回合的原始紀錄 |
| `report.md`、`report-wide.md` | `summarize.py` 產生的報告 |

`run.py` 的 stdout log 含本機路徑，沒有提交，並由 `.gitignore` 排除；`summarize.py` 在找不到它們時只略過成功數的交叉核對。
