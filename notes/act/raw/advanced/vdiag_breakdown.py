"""Per-step readings of the Visual-CST color reader in a rollout (progress.visual_steps, rollout.py
--visual_sorting_target, commit d8dda17): where do the misreads come from? (exp log 12.19)

visual_steps[e][t] = [bridge, cylinder, triangle, bin_1, bin_2, bin_3] colors read at policy step t (palette indices
in visual_sorting_target.COLORS order). Prints, per step t: how many episodes read the bins right, the blocks right,
and the bins as a repeated color (the fallback that sends two blocks to one bin); then each episode with any misread
step, as one line per step range with the same reading.
Usage: python3 vdiag_breakdown.py <rollout.jsonl> [...]"""
import json
import sys

COLORS = ("red", "yellow", "green", "cyan", "blue", "purple")
BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
VOTE_STEPS = 10

for path in sys.argv[1:]:
    eps = [e for e in map(json.loads, open(path)) if e.get("type") == "episode"]
    print(f"=== {path}: {len(eps)} episodes, success {sum(e['status'] == 'succeeded' for e in eps)}")
    n_steps = max(len(e["progress"]["visual_steps"]) for e in eps)
    rows = []
    for t in range(n_steps):
        bins_ok = blocks_ok = dup = n = 0
        for e in eps:
            p = e["progress"]
            if t >= len(p["visual_steps"]):
                continue
            truth = [COLORS.index(p["block_colors"][b]) for b in BLOCKS] + [COLORS.index(p["bin_colors"][b]) for b in BINS]
            r = p["visual_steps"][t]
            n += 1
            bins_ok += r[3:] == truth[3:]
            blocks_ok += r[:3] == truth[:3]
            dup += len(set(r[3:])) < 3
        rows.append((t, n, bins_ok, blocks_ok, dup))
    print("step  n  bins_right  blocks_right  bins_repeated")
    for t, n, a, b, d in rows:
        print(f"{t:4d} {n:3d} {a:6d} {b:12d} {d:12d}")
    print("episodes with any misread step (s = success, F = failure; steps < 10 vote):")
    for e in eps:
        p = e["progress"]
        truth = [COLORS.index(p["block_colors"][b]) for b in BLOCKS] + [COLORS.index(p["bin_colors"][b]) for b in BINS]
        steps = p["visual_steps"]
        if all(r == truth for r in steps):
            continue
        runs, start = [], 0
        for t in range(1, len(steps) + 1):
            if t == len(steps) or steps[t] != steps[start]:
                runs.append((start, t - 1, steps[start]))
                start = t
        def show(r):
            names = [COLORS[c][:3] if c == truth[i] else COLORS[c][:3].upper() for i, c in enumerate(r)]
            return " ".join(names[:3]) + " | " + " ".join(names[3:])
        tag = "s" if e["status"] == "succeeded" else "F"
        print(f"  ep {e['episode']:3d} {tag} votes {p['visual_votes']} right {p.get('visual_target_right')}"
              f"  truth {' '.join(COLORS[c][:3] for c in truth[:3])} | {' '.join(COLORS[c][:3] for c in truth[3:])}")
        for a, b, r in runs:
            print(f"      steps {a:2d}-{b:2d}: {show(r)}" + ("   (wrong = UPPER)" if r != truth else ""))
