"""Check that rollout logs faced the same initial conditions: compare each episode's factors
(object positions, lighting, colors) by episode index, and as an unordered set.
Usage: python3 compare_factors.py ref.jsonl other.jsonl [...]"""
import json, sys

def load(path):
    eps = [json.loads(l) for l in open(path)]
    return {e["episode"]: e["factors"] for e in eps if e.get("type") == "episode"}

def key(f, nd=4):
    def r(x):
        if isinstance(x, dict): return tuple(sorted((k, r(v)) for k, v in x.items()))
        if isinstance(x, list): return tuple(r(v) for v in x)
        return round(x, nd) if isinstance(x, float) else x
    return r(f)

ref_path, *others = sys.argv[1:]
ref = load(ref_path)
print(f"ref {ref_path}: {len(ref)} episodes")
for p in others:
    o = load(p)
    common = sorted(set(ref) & set(o))
    same_idx = sum(key(ref[i]) == key(o[i]) for i in common)
    same_set = len({key(f) for f in ref.values()} & {key(f) for f in o.values()})
    parts = {k: sum(key(ref[i].get(k)) == key(o[i].get(k)) for i in common) for k in ref[common[0]]} if common else {}
    print(f"{p}: {len(o)} eps, same by index {same_idx}/{len(common)}, same as set {same_set}, per factor {parts}")
