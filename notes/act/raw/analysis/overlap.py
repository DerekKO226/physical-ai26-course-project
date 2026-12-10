import re, json, glob, math, sys
B = ["green_block", "blue_block", "red_block"]
def load_store(name):
    t = open(f"stores/{name}/dataset.ttl").read()
    pat = re.compile(r"episode/(\d+)/object/(\w+)/position> a cp:Position ;\s*cp:positionX ([\d.\-e]+) ;\s*cp:positionY ([\d.\-e]+)")
    eps = {}
    for ep, ob, x, y in pat.findall(t):
        eps.setdefault(int(ep), {})[ob] = (float(x), float(y))
    return [tuple(c for b in B for c in e[b]) for _, e in sorted(eps.items()) if all(b in e for b in B)]
def load_log(path):
    out = []
    for line in open(path):
        d = json.loads(line)
        if d.get("type") == "episode":
            p = d["factors"]["object_position"]
            out.append(tuple(c for b in B for c in p[b][:2]))
    return out
train = load_store("toyblocks_v6_base") + load_store("toyblocks_v6_extra")
R = "notes/act/raw/rollout/"
ev = []
for f in ["act_v6_te_rollout_20261209-052259.jsonl", "act_v6_te_s0_rollout_20261209-124601.jsonl",
          "act_v6_te_s123_rollout_20261209-132111.jsonl", "act_v6_te_s2026_rollout_20261209-135941.jsonl"]:
    ev += load_log(R + f)
print("train eps", len(train), "eval eps", len(ev))
def d(a, b):  # max over blocks of xy distance (cm)
    return max(math.dist(a[i:i+2], b[i:i+2]) for i in (0, 2, 4)) * 100
nn = sorted(min(d(e, t) for t in train) for e in ev)
exact = sum(1 for x in nn if x < 0.05)
print(f"eval->train nearest (max over 3 blocks, cm): min {nn[0]:.2f} median {nn[len(nn)//2]:.2f} max {nn[-1]:.2f}; <0.5mm: {exact}")
tt = sorted(min(d(a, b) for j, b in enumerate(train) if j != i) for i, a in enumerate(train))
print(f"train->train nearest (cm): min {tt[0]:.2f} median {tt[len(tt)//2]:.2f} max {tt[-1]:.2f}")
# per-block nearest
for k, b in enumerate(B):
    i = 2 * k
    v = sorted(min(math.dist(e[i:i+2], t[i:i+2]) for t in train) * 100 for e in ev)
    print(f"  {b}: per-block nearest demo cm min {v[0]:.2f} median {v[len(v)//2]:.2f}")
