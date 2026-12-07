"""Pool rollout logs (with `progress`) and break failures down.

Usage: python3 failure_breakdown.py <jsonl> [<jsonl> ...]
Per run: first block that failed, per-block in-box / lifted-but-not-in-box / never lifted (<2 cm),
median success time, and per-block success by offset from the eval centre (dx, dy bins <-1 / mid / >1 cm).
"""
import json, statistics as st, sys

C = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
B = list(C)


def load(f):
    return [d for d in map(json.loads, open(f)) if d.get("type") == "episode" and "progress" in d]


def name(f):
    return f.rsplit("/", 1)[-1].split("_x4")[0].split("_rollout")[0]


runs = {name(f): load(f) for f in sys.argv[1:]}
print("run | succ | first failing g/b/r | per block: in box / lifted>5cm not in box / lift<2cm | succ time median s")
for r, eps in runs.items():
    first = dict.fromkeys(B, 0); per = {b: [0, 0, 0] for b in B}; t = []
    for e in eps:
        p = e["progress"]; ib = p["objects_in_box"]; lift = p.get("lift_m", {})
        for b in B:
            per[b][0 if ib[b] else 1 if lift.get(b, 0) > 0.05 else 2] += ib[b] or lift.get(b, 0) > 0.05 or lift.get(b, 0) < 0.02
        if e["status"] == "succeeded":
            t.append(max(p["first_in_box_s"].values()))
        else:
            first[next(b for b in B if not ib[b])] += 1
    s = sum(e["status"] == "succeeded" for e in eps)
    print(f"{r:24s} {s:2d}/{len(eps)} | " + "/".join(f"{first[b]:2d}" for b in B) + " | "
          + "  ".join(f"{b[0]} {per[b][0]:2d}/{per[b][1]:2d}/{per[b][2]:2d}" for b in B)
          + f" | {st.median(t) if t else 0:.1f}")

for b in B:
    for axis in (0, 1):
        print(f"\n{b} by d{'xy'[axis]} (cm): <-1 | mid | >1")
        tot = [[0, 0] for _ in range(3)]
        for r, eps in runs.items():
            bins = [[0, 0] for _ in range(3)]
            for e in eps:
                v = (e["factors"]["object_position"][b][axis] - C[b][axis]) * 100
                i = 0 if v < -1 else 2 if v > 1 else 1
                ok = e["progress"]["objects_in_box"][b]
                bins[i][0] += ok; bins[i][1] += 1; tot[i][0] += ok; tot[i][1] += 1
            print(f"  {r:24s} " + "  ".join(f"{a:3d}/{n:3d}" for a, n in bins))
        print(f"  {'(pooled)':24s} " + "  ".join(f"{a:3d}/{n:3d}" for a, n in tot))
