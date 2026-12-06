# 給助教的訊息草稿 (未送出)

依據：experiment_log §9.8、9.9、9.13、9.14。送出前先告知隊友。兩個版本內容相同，擇一使用。

---

## 中文版

助教好，

我們在做 Toy Blocks Collection 的評估時，發現 rollout 每一輪的第一次推論，policy 看到的相機影像是**上一輪最後一幀**，不是 reset 後的新場景。想確認這是否為預期行為，以及排行榜評估是否也是如此。

**原因**：task 的 env cfg 沒有設定 `num_rerenders_on_reset`，沿用 IsaacLab 預設值 0，所以 reset 後不重新渲染。相機的 `update_period = 1/30 s` (模擬 1/60 s)，reset 後第 1 步也不會重讀，舊影像會一直用到第 2 步。IsaacLab 自己有相機的任務 (例如 stack visuomotor) 會設成 1-3。

**影響**：
- 平行 env 時，先結束的 env 會被自動 reset 成新的隨機場景，policy 繼續對它動作到整輪結束，所以下一輪看到的舊畫面常是「另一個場景、夾爪下方有方塊」。我們的 trace 裡有 episode 因此在第 0.3 秒就閉合夾爪，錯過第一次夾取
- 錄製 (`generate.py`) 的資料第一幀是新場景，所以這是訓練與評估之間的不一致
- 對整體成功率：我們的 ACT 在修正前後各跑 50 eps，43% (150 eps) vs 40% (50 eps)，差異在誤差內。對每輪開頭規劃較長動作的 policy 影響可能較大

**驗證方式**：在 `rollout.py` 設定 `env_cfg.num_rerenders_on_reset = 3` 後，第 2 輪開頭的影像與再多渲染一次的影像平均差從 53.5 降到 0.8 (0-255)。設成 1 不夠。(第 1 輪開頭在場景剛建立時另有差異，rerender 次數無影響。)

**想請問**：
1. 排行榜的私有測試設定是否也是 `num_rerenders_on_reset = 0`？
2. 是否會修正？如果會，我們的評估也想改用相同設定，讓報告數字與排行榜一致。

謝謝！

---

## English version

Hi TA,

While evaluating our Toy Blocks Collection policy, we noticed that at the first inference of every rollout round, the policy receives the **last camera frame of the previous round** instead of the freshly reset scene. We would like to check whether this is intended, and whether the leaderboard evaluation behaves the same way.

**Cause**: the task's env cfg does not set `num_rerenders_on_reset`, so it keeps the IsaacLab default of 0 and the cameras are not re-rendered after a reset. The cameras use `update_period = 1/30 s` (sim step 1/60 s), so the first step after a reset does not refresh them either, and the old image is used until step 2. IsaacLab's own camera tasks (e.g. stack visuomotor) set it to 1-3.

**Effect**:
- With parallel envs, an env that finishes early is auto-reset to a new random scene and keeps receiving actions until the round ends, so the stale frame often shows a different scene with a block right under the gripper. In our traces, some episodes close the gripper at 0.3 s because of it and miss the first grasp.
- Recorded demonstrations (`generate.py`) start with a fresh frame, so this is a mismatch between training data and evaluation.
- On the overall success rate, our ACT policy shows no measurable change: 43% (150 eps) without the fix vs 40% (50 eps) with it. Policies that plan a long action sequence at the start of a round may be affected more.

**How we checked**: with `env_cfg.num_rerenders_on_reset = 3` in `rollout.py`, the mean difference between the round-2 start image and the image after one more render drops from 53.5 to 0.8 (0-255 scale). A value of 1 is not enough. (The very first round shows a separate difference right after scene creation, which the rerender count does not change.)

**Questions**:
1. Does the private leaderboard configuration also use `num_rerenders_on_reset = 0`?
2. Will this be changed? If so, we would like to use the same setting so that the numbers in our report match the leaderboard.

Thank you!
