"""Analyse REMOTE_TESTS items 5 and 4 against the graded runs. Standard library only.

    python3 report/scripts/analyze_remote_tests.py [item5] [item4]

Item 5: completion time of act_v6 (eric) and avg003 (jackson) on the official evaluation. The completion time of a
succeeded episode is the last block's progress.first_in_box_s (the episode ends when all three are in the box).
Item 4: v2b with temporal ensembling (n_action_steps 1, k = 0.01) on the harder evaluation, paired with the graded
v2b runs (100-step open loop). Both items first check that each episode faced the same scene as the graded run.
"""

import json
import math
import statistics
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
INCOMING = REPORT / "incoming"  # rollout logs returned for REMOTE_TESTS items 4 and 5
GRADED = REPORT / "data" / "eval"
GREEN_NOMINAL_Y = 0.82


def episodes(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r["type"] == "episode"]


def pairing(new: list[dict], old: list[dict]) -> tuple[float, int]:
    """Max position difference (mm) over all blocks and episodes, and the number of lighting mismatches."""
    assert [e["episode"] for e in new] == [e["episode"] for e in old]
    diff, light = 0.0, 0
    for a, b in zip(new, old):
        pa, pb = a["factors"]["object_position"], b["factors"]["object_position"]
        diff = max(diff, *(math.dist(pa[k], pb[k]) * 1000 for k in pb))
        la, lb = a["factors"].get("lighting"), b["factors"].get("lighting")
        light += any(abs(x - y) > 1e-6 for x, y in zip(la["rect_light"], lb["rect_light"]))
    return diff, light


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided sign / McNemar test p-value for k of n discordant pairs."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher exact test of the 2x2 table [[a, b], [c, d]]."""
    n, r1, c1 = a + b + c + d, a + b, a + c

    def p(x: int) -> float:
        return math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)

    observed = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= observed * (1 + 1e-9)))


def quantile(values: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def completion(e: dict) -> float | None:
    if e["status"] != "succeeded":
        return None
    return max(e["progress"]["first_in_box_s"].values())


def item5() -> None:
    print("== Item 5: completion time, official evaluation (seeds 42, 31415, 27182 x 50) ==")
    seeds = (42, 31415, 27182)
    models = {"eric": "act_v6 (k=0.01)", "jackson": "avg003 (k=0.003)"}
    data = {}
    for m in models:
        data[m] = []
        for s in seeds:
            new = episodes(INCOMING / "5" / f"{m}_seed-{s}.jsonl")
            old = episodes(GRADED / "runs" / m / f"seed-{s}.jsonl")
            diff, light = pairing(new, old)
            same = sum(a["status"] == b["status"] for a, b in zip(new, old))
            print(f"  {m:8s} seed {s:5d}: {sum(e['status'] == 'succeeded' for e in new)}/50 succeeded;"
                  f" vs graded run: max position diff {diff:.3f} mm, lighting mismatches {light},"
                  f" same outcome {same}/50")
            data[m] += new
    print()
    print(f"  {'model':18s} {'n':>4s} {'median':>8s} {'P95':>8s} {'mean':>8s} {'min':>7s} {'max':>7s}"
          f"   first-in-box medians (green / blue / red)")
    times = {}
    for m, label in models.items():
        t = [completion(e) for e in data[m]]
        times[m] = t
        ok = [x for x in t if x is not None]
        blocks = {b: statistics.median(e["progress"]["first_in_box_s"][b] for e in data[m]
                                       if e["status"] == "succeeded")
                  for b in ("green_block", "blue_block", "red_block")}
        print(f"  {label:18s} {len(ok):4d} {statistics.median(ok):8.2f} {quantile(ok, 0.95):8.2f}"
              f" {statistics.mean(ok):8.2f} {min(ok):7.2f} {max(ok):7.2f}   "
              + " / ".join(f"{v:.2f}" for v in blocks.values()))
    pairs = [(a, b) for a, b in zip(times["eric"], times["jackson"]) if a is not None and b is not None]
    d = [a - b for a, b in pairs]
    faster = sum(x < 0 for x in d)
    slower = sum(x > 0 for x in d)
    print()
    print(f"  paired (both succeeded): {len(pairs)} episodes; act_v6 - avg003: median {statistics.median(d):+.3f} s,"
          f" mean {statistics.mean(d):+.3f} s, IQR {quantile(d, 0.25):+.3f} to {quantile(d, 0.75):+.3f} s")
    print(f"  act_v6 faster in {faster}, slower in {slower}, tied in {len(d) - faster - slower};"
          f" sign test p = {binom_two_sided(faster, faster + slower):.3g}")


def item4() -> None:
    print("== Item 4: v2b + temporal ensembling (k=0.01), harder evaluation (seeds 16180, 14142 x 50) ==")
    old_all, new_all = [], []
    for s in (16180, 14142):
        new = episodes(INCOMING / "4" / f"v2b_te_seed-{s}.jsonl")
        old = episodes(GRADED / "wide" / "ashley" / f"seed-{s}.jsonl")
        diff, light = pairing(new, old)
        print(f"  seed {s}: open loop {sum(e['status'] == 'succeeded' for e in old)}/50,"
              f" ensembling {sum(e['status'] == 'succeeded' for e in new)}/50;"
              f" max position diff {diff:.3f} mm, lighting mismatches {light}")
        old_all += old
        new_all += new
    ok_old = [e["status"] == "succeeded" for e in old_all]
    ok_new = [e["status"] == "succeeded" for e in new_all]
    gained = sum((not a) and b for a, b in zip(ok_old, ok_new))
    lost = sum(a and (not b) for a, b in zip(ok_old, ok_new))
    print(f"  total: open loop {sum(ok_old)}/100, ensembling {sum(ok_new)}/100;"
          f" discordant: fixed {gained}, broken {lost}; McNemar exact p = {binom_two_sided(gained, gained + lost):.3g}")
    far = [(e["factors"]["object_position"]["green_block"][1] - GREEN_NOMINAL_Y) * 100 > 3 for e in old_all]
    for name, sel in (("green dy > +3 cm", far), ("green dy <= +3 cm", [not f for f in far])):
        n = sum(sel)
        f_old = sum(s and not o for s, o in zip(sel, ok_old))
        f_new = sum(s and not o for s, o in zip(sel, ok_new))
        g = sum(s and (not a) and b for s, a, b in zip(sel, ok_old, ok_new))
        lo = sum(s and a and (not b) for s, a, b in zip(sel, ok_old, ok_new))
        print(f"  {name:18s}: n={n:3d}; failures open loop {f_old}, ensembling {f_new};"
              f" fixed {g}, broken {lo}; McNemar p = {binom_two_sided(g, g + lo):.3g}")
    nf = sum(far)
    fails_far = sum(f and not o for f, o in zip(far, ok_new))
    fails_near = sum((not f) and not o for f, o in zip(far, ok_new))
    print(f"  ensembling: far {fails_far}/{nf} fail vs other {fails_near}/{100 - nf};"
          f" Fisher p = {fisher_two_sided(fails_far, nf - fails_far, fails_near, 100 - nf - fails_near):.3g}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["item5", "item4"]
    for name in which:
        globals()[name]()
        print()
