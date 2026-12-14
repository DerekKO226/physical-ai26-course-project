"""Per-block breakdown of color sorting rollout logs: lifted / right bin / wrong bin / outside, color confusion, shape -> bin,
right-bin rate split by the answer bin (exposes fixed position preference)."""
import json, sys, math
from collections import Counter, defaultdict

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)

for path in sys.argv[1:]:
    eps = [json.loads(l) for l in open(path)]
    eps = [e for e in eps if e.get("type") == "episode"]
    n = len(eps); succ = sum(e["status"] == "succeeded" for e in eps)
    lo, hi = wilson(succ, n)
    print(f"=== {path}: success {succ}/{n} (CI {lo:.1f}-{hi:.1f}%)")
    stat = Counter(); per_shape = defaultdict(Counter); conf = defaultdict(Counter); shape_bin = defaultdict(Counter)
    nright = Counter(); by_answer = defaultdict(Counter)
    for e in eps:
        p = e["progress"]; r = 0
        for b in ("bridge", "cylinder", "triangle"):
            lifted = p["lift_m"][b] is not None and p["lift_m"][b] > 0.05
            pl = p["placed_in"][b]; tg = p["target_bin"][b]
            if pl is None: k = "lifted, not in bin" if lifted else "not lifted"
            elif pl == tg: k = "right bin"; r += 1
            else: k = "wrong bin"
            stat[k] += 1; per_shape[b][k] += 1
            conf[p["block_colors"][b]][p["bin_colors"][pl] if pl else "-"] += 1
            shape_bin[b][pl or "-"] += 1
            by_answer[b][(tg, "n")] += 1; by_answer[b][(tg, "right")] += pl == tg
        nright[r] += 1
    tot = sum(stat.values())
    print("  blocks:", ", ".join(f"{k} {v} ({v/tot*100:.0f}%)" for k, v in stat.most_common()))
    for b, c in per_shape.items(): print(f"  {b:9s}", dict(c))
    print("  episodes by #right:", dict(sorted(nright.items())))
    print("  shape -> placed bin:", {b: dict(sorted(c.items())) for b, c in shape_bin.items()})
    bins = sorted({k[0] for c in by_answer.values() for k in c})
    print("  right / n by answer bin:", "  ".join(f"{b}: " + " ".join(f"{t} {c[(t, 'right')]}/{c[(t, 'n')]}" for t in bins) for b, c in by_answer.items()))
    off = {b: (sum(c[(t, 'right')] for t in bins if t != max(bins, key=lambda t: shape_bin[b][t])),
               sum(c[(t, 'n')] for t in bins if t != max(bins, key=lambda t: shape_bin[b][t]))) for b, c in by_answer.items()}
    print("  right when answer != most-used bin:", ", ".join(f"{b} {k}/{n} ({k/max(n,1)*100:.0f}%)" for b, (k, n) in off.items()))
    cols = sorted({c for d in conf.values() for c in d})
    print("  color confusion (row block color, col color of bin placed in):")
    print("   " + "".join(f"{c:>8s}" for c in cols))
    for bc in sorted(conf): print(f"   {bc:7s}" + "".join(f"{conf[bc][c]:>8d}" for c in cols)[1:])
