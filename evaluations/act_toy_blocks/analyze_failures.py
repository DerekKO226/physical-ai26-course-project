"""Relate one model's failures to the scene factors of its rollout logs. Standard library only.

    python3 evaluations/act_toy_blocks/analyze_failures.py [--model ashley] [--runs runs wide]

For each factor it prints the AUC, the chance that a failed episode has a larger value than a
succeeded one (0.5 means no relation), with a two-sided permutation p-value. Block offsets are
relative to the nominal positions of the eval file, in cm; +y points away from the robot base.
"""

import argparse
import itertools
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOMINAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
ROBOT_BASE = (3.3, 0.35)
FACTORS = {
    "green dx": "g_dx", "green dy": "g_dy", "blue dx": "b_dx", "blue dy": "b_dy",
    "red dx": "r_dx", "red dy": "r_dy", "green reach": "g_reach", "blue reach": "b_reach",
    "red reach": "r_reach", "max reach": "max_reach", "max |offset|": "max_offset",
    "min block distance": "min_distance", "light intensity": "intensity", "color temperature": "temperature",
}


def episodes(runs: str, model: str) -> list[dict]:
    rows = []
    for path in sorted((HERE / runs / model).glob("seed-*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["type"] != "episode":
                continue
            pos = record["factors"]["object_position"]
            row = {"failed": record["status"] != "succeeded"}
            for name, (x, y) in NOMINAL.items():
                key = name[0]
                row[f"{key}_dx"] = (pos[name][0] - x) * 100
                row[f"{key}_dy"] = (pos[name][1] - y) * 100
                row[f"{key}_reach"] = math.dist(pos[name][:2], ROBOT_BASE) * 100
            row["max_reach"] = max(row[f"{k}_reach"] for k in "gbr")
            row["max_offset"] = max(max(abs(row[f"{k}_dx"]), abs(row[f"{k}_dy"])) for k in "gbr")
            row["min_distance"] = min(math.dist(pos[a][:2], pos[b][:2]) * 100
                                      for a, b in itertools.combinations(NOMINAL, 2))
            row["intensity"], row["temperature"] = record["factors"]["lighting"]["rect_light"]
            rows.append(row)
    return rows


def auc(values: list[float], failed: list[bool]) -> float:
    bad = [v for v, f in zip(values, failed) if f]
    good = [v for v, f in zip(values, failed) if not f]
    return sum((b > g) + 0.5 * (b == g) for b in bad for g in good) / (len(bad) * len(good))


def permutation_p(values: list[float], failed: list[bool], n: int = 4000) -> float:
    rng = random.Random(0)
    observed = abs(auc(values, failed) - 0.5)
    labels, hits = list(failed), 0
    for _ in range(n):
        rng.shuffle(labels)
        hits += abs(auc(values, labels) - 0.5) >= observed
    return (hits + 1) / (n + 1)


def bins(rows: list[dict], key: str, edges: list[float]) -> str:
    parts = []
    for lo, hi in itertools.pairwise(edges):
        chosen = [r for r in rows if lo <= r[key] < hi or (hi == edges[-1] and r[key] == hi)]
        parts.append(f"[{lo:+g}, {hi:+g}): {sum(r['failed'] for r in chosen)}/{len(chosen)}")
    return "  ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ashley")
    parser.add_argument("--runs", nargs="+", default=["runs", "wide"])
    args = parser.parse_args()
    sets = {runs: episodes(runs, args.model) for runs in args.runs}
    sets["all"] = [r for runs in args.runs for r in sets[runs]]
    for name, rows in sets.items():
        failed = [r["failed"] for r in rows]
        print(f"\n== {name}: {sum(failed)}/{len(rows)} failed")
        if not any(failed) or all(failed):
            continue
        for label, key in FACTORS.items():
            values = [r[key] for r in rows]
            print(f"{label:20s} AUC {auc(values, failed):.2f}  p {permutation_p(values, failed):.4f}")
        span = max(abs(r["g_dy"]) for r in rows)
        edges = [-5, -3, -1, 1, 3, 5] if span > 3.05 else [-3, -1, 1, 3]
        print("green dy (cm), failed/n:", bins(rows, "g_dy", edges))


if __name__ == "__main__":
    main()
