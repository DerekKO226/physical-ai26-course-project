"""Summarize the `progress` records of instrumented rollout logs (rollout.py commit 28b2cca and later;
lift_m, for missed vs dropped, needs the lift commit).

Usage: python progress_summary.py <log.jsonl> [<log.jsonl> ...]
"""
import json
import sys
from collections import Counter
from statistics import mean, median

LIFT_THRESHOLD = 0.05  # m above the start height that counts as lifted (grasped)


def summarize(path: str) -> None:
    eps = [json.loads(l) for l in open(path)]
    eps = [e for e in eps if e.get("type") == "episode" and "progress" in e]
    ok = [e for e in eps if e["status"] == "succeeded"]
    bad = [e for e in eps if e["status"] != "succeeded"]
    print(f"== {path.split('/')[-1]}: {len(ok)}/{len(eps)} succeeded")
    print("  num_in_box (all):", dict(sorted(Counter(e["progress"]["num_in_box"] for e in eps).items())))
    names = list(eps[0]["progress"]["objects_in_box"])
    for name in names:
        n = sum(e["progress"]["objects_in_box"][name] for e in eps)
        t = [e["progress"]["first_in_box_s"][name] for e in eps if e["progress"]["first_in_box_s"][name] is not None]
        print(f"  {name}: in box at end {n}/{len(eps)}, ever entered {len(t)}/{len(eps)}, first entry median {median(t) if t else '-'} s")
    if bad:
        print("  failed: in-box pattern (green, blue, red):",
              dict(Counter(tuple(int(e["progress"]["objects_in_box"][n]) for n in names) for e in bad).most_common()))
        print(f"  failed: idle_fraction mean {mean(e['progress']['idle_fraction'] for e in bad):.3f}, "
              f"max_idle_s median {median(e['progress']['max_idle_s'] for e in bad):.2f}, max {max(e['progress']['max_idle_s'] for e in bad):.2f}")
    if bad and "lift_m" in bad[0]["progress"]:
        # Same threshold as scripts/datagen/diagnose_state_machine.py --lift_threshold.
        for name in names:
            out = [e["progress"] for e in bad if not e["progress"]["objects_in_box"][name]]
            dropped = sum(p["lift_m"][name] > LIFT_THRESHOLD for p in out)
            lifts = [p["lift_m"][name] for p in out]
            print(f"  failed, {name} not in box: {len(out)} = missed {len(out) - dropped} + dropped {dropped}"
                  + (f" (lift median {median(lifts):.3f} m)" if lifts else ""))
    if ok:
        print(f"  succeeded: duration median {median(e['progress']['tracked_steps'] for e in ok) / 60:.1f} s, "
              f"idle_fraction mean {mean(e['progress']['idle_fraction'] for e in ok):.3f}")


for p in sys.argv[1:]:
    summarize(p)
