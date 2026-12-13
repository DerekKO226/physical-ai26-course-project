"""Recompute published metrics from the two episode tables (Python 3.10+)."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent / "results"


def read_groups(name):
    groups = defaultdict(dict)
    with (root / name).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows = groups[row["suite"], row["model"]]
            key = int(row["seed"]), int(row["episode"])
            assert key not in rows and row["status"] in ("failed", "succeeded")
            rows[key] = row
    return groups


def success(row):
    return row["status"] == "succeeded"


def stats(rows):
    times = sorted((int(r["tracked_steps"]) + 1) / 60 for r in rows if success(r))
    return len(times), len(rows), round(median(times), 4), round(times[(95*len(times)-1)//100], 4)


def by_case(rows):
    cases = {(r["seed"], r["case_id"]): r for r in rows}
    assert len(cases) == len(rows)
    return cases


def paired(reference, candidate):
    a, b = by_case(reference), by_case(candidate)
    pairs = [(a[k], b[k]) for k in a.keys() & b.keys()]
    saved = [(int(x["tracked_steps"]) - int(y["tracked_steps"])) / 60
             for x, y in pairs if success(x) and success(y)]
    return dict(matched=len(pairs), both_success=len(saved),
                recovered=sum(not success(x) and success(y) for x, y in pairs),
                lost=sum(success(x) and not success(y) for x, y in pairs),
                faster=sum(t > 0 for t in saved),
                median_seconds_saved=round(median(saved), 4) if saved else None)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    early = read_groups("early.csv")
    assert sum(map(len, early.values())) == 190
    for (suite, model), group in early.items():
        print(suite, model, sum(map(success, group.values())), "/", len(group))
    audit = json.loads((root / "audit-1213.json").read_text())
    dev = json.loads((root / "selection.json").read_text())
    audit["development"] = {"stats": dev["scores"], "paired": {}}
    groups = read_groups("episodes.csv")
    assert sum(map(len, groups.values())) == 1540
    assert set(groups) == {(s, m) for s, g in audit.items() for m in g["stats"]}
    print("suite model successes trials median_s p95_s")
    for suite, data in audit.items():
        for model, expected in data["stats"].items():
            rows = groups[suite, model].values()
            actual = stats(rows)
            assert actual == tuple(expected[k] for k in (
                "successes", "trials", "median_success_seconds", "p95_success_seconds"))
            print(suite, model, *actual)
        for key, expected in data["paired"].items():
            a, b = key.split(" to ")
            result = paired(groups[suite, a].values(), groups[suite, b].values())
            assert result == expected, (suite, key, result)
    print("All v6 summary and pair checks passed.")


if __name__ == "__main__":
    main()
