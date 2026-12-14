"""Statistics for color sorting rollout logs (jsonl from scripts/rollout.py).

usage: python paired_stats.py RUN.jsonl [RUN2.jsonl ...]

Per run, a permutation test of "does the placement depend on the answer": keep each episode's actual placements,
shuffle the answers (target_bin of all three blocks together) across episodes, 20000 times. Reports the expected
count and one-sided p for whole-episode success and for right-bin counts per shape (handles position preference,
unlike comparing to 1/3).
Per pair of runs, an exact McNemar test on per-episode success (only meaningful when the runs share initial
conditions by episode index; check with compare_factors.py).
"""
import json, sys, random
from math import comb

SHAPES = ("bridge", "cylinder", "triangle")
N_PERM = 20000


def load(path):
    eps = [json.loads(l) for l in open(path)]
    return sorted((e for e in eps if e.get("type") == "episode"), key=lambda e: e["episode"])


def counts(placed, targets):
    succ = sum(all(p[b] == t[b] for b in SHAPES) for p, t in zip(placed, targets))
    return [succ] + [sum(p[b] == t[b] for p, t in zip(placed, targets)) for b in SHAPES]


def permutation(eps, rng):
    placed = [e["progress"]["placed_in"] for e in eps]
    targets = [e["progress"]["target_bin"] for e in eps]
    actual = counts(placed, targets)
    tot = [0] * len(actual); ge = [0] * len(actual)
    for _ in range(N_PERM):
        sh = targets[:]; rng.shuffle(sh)
        c = counts(placed, sh)
        for i, v in enumerate(c):
            tot[i] += v; ge[i] += v >= actual[i]
    return actual, [t / N_PERM for t in tot], [(g + 1) / (N_PERM + 1) for g in ge]


def mcnemar(a, b):
    sa = {e["episode"]: e["status"] == "succeeded" for e in a}
    sb = {e["episode"]: e["status"] == "succeeded" for e in b}
    common = sorted(sa.keys() & sb.keys())
    both = sum(sa[i] and sb[i] for i in common)
    only_a = sum(sa[i] and not sb[i] for i in common)
    only_b = sum(sb[i] and not sa[i] for i in common)
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return len(common), both, only_a, only_b, p


if __name__ == "__main__":
    rng = random.Random(0)
    runs = [(p, load(p)) for p in sys.argv[1:]]
    labels = ["episode success"] + [f"{b} right" for b in SHAPES]
    for path, eps in runs:
        actual, exp, p = permutation(eps, rng)
        print(f"=== {path} ({len(eps)} eps), permutation test, {N_PERM} shuffles of answers across episodes")
        for lab, a, e, pv in zip(labels, actual, exp, p):
            print(f"  {lab:16s} actual {a:3d}/{len(eps)}  expected if unrelated {e:5.1f}  one-sided p {pv:.4f}")
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            n, both, oa, ob, p = mcnemar(runs[i][1], runs[j][1])
            print(f"McNemar {runs[i][0]} vs {runs[j][0]}: {n} paired eps, both {both}, only first {oa}, only second {ob}, exact p {p:.3f}")
