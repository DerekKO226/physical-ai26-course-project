"""Verify archived local rollouts. No model, simulator or third-party dependencies needed."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

# Model -> (successes, attempts). Never pool overlapping stages.
expected = {
    "pilot32": {"mean678": (32, 32), "m1360": (32, 32)},
    "pilot50": {"mean678": (50, 50), "m1360": (50, 50)},
    "audit": {"mean678": (60, 60), "m1360": (59, 60)},
    "blind": {"mean678": (99, 100), "m1360": (99, 100), "edges": (100, 100), "guard25": (98, 100)},
    "long": {"mean678": (50, 50), "m1360": (50, 50), "edges": (49, 50)},
    "outer32": {"edges": (31, 32), "m1360": (30, 32)},
    "replay": {"m1360": (15, 20), "fix19": (20, 20)},
    "fresh": {"m1360": (119, 120), "fix19": (117, 120)},
    "series": {"fix19": (200, 200)},
}
groups = defaultdict(list)
with Path(__file__).with_name("episodes.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        assert row["success"] in {"0", "1"}
        assert bool(row["steps"]) == (row["success"] == "1")
        assert bool(row["batch_wall_s"]) == (row["episode"] == "0")
        groups[row["stage"], row["model"]].append(row)
assert set(groups) == {(stage, m) for stage, models in expected.items() for m in models}
for stage, models in expected.items():
    scenes = []
    print(stage)
    for model, target in models.items():
        rows = groups[stage, model]
        times = [int(r["steps"]) / 60 for r in rows if r["steps"]]
        assert (len(times), len(rows)) == target, (stage, model)
        keys = {(r["condition"], r["seed"], r["scene_sha256"]) for r in rows}
        assert len(keys) == len(rows)
        scenes.append(keys)
        wall = sum(float(r["batch_wall_s"] or 0) for r in rows)
        print(f"  {model}: {len(times)}/{len(rows)}, median {median(times):.3f} s, wall {wall:.1f} s")
        for c in sorted({r["condition"] for r in rows}):
            subset = [r for r in rows if r["condition"] == c]
            print(f"    {c}: {sum(int(r['success']) for r in subset)}/{len(subset)}")
    common = len(set.intersection(*scenes))
    assert common == {"pilot50": 26, "long": 12}.get(stage, len(rows)), stage
    print(f"  Shared scenes: {common}")
