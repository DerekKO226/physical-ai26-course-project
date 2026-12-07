# per demo episode: length (frames) of the longest static window in fixed phase windows, using commanded action (arm joints)
import numpy as np, pandas as pd, glob, sys
def runs(x, thr):
    # longest run where the action stays within thr of the run's first frame (all arm joints)
    best = (0, 0); i = 0; T = len(x)
    while i < T:
        j = i + 1
        while j < T and np.abs(x[j] - x[i]).max() < thr: j += 1
        if j - i > best[0]: best = (j - i, i)
        i = j
    return best
for ds in sys.argv[1:]:
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"datasets/local/{ds}/data/*/*.parquet"))])
    res = []
    for ep, x in d.groupby("episode_index"):
        x = x.sort_values("frame_index"); a = np.stack(x["action"].values); s = np.stack(x["observation.state"].values)
        g = a[:, 7]
        # find close (-) / open (+) transitions
        ch = np.where(np.diff(np.sign(g)) != 0)[0] + 1
        segs = []
        prev = 0
        for c in ch:
            n, i = runs(s[prev:c, :7], 0.003)  # static state just before each gripper toggle
            # static run that ends close to the toggle
            segs.append(n)
            prev = c
        res.append(segs)
    L = min(len(r) for r in res); r = np.array([x[:L] for x in res])
    print(f"{ds} ({len(res)} eps): longest static run (frames) before each gripper toggle [close g, open g, close b, open b, close r, open r]")
    print("   median", np.median(r, 0).astype(int), " p10", np.percentile(r, 10, 0).astype(int), " p90", np.percentile(r, 90, 0).astype(int))
