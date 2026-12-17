"""One line per episode of a color-matching rollout log: block colors, box of each block: target / matcher / placed.
Usage: python3 episodes_brief.py LOG.jsonl"""
import json, sys
B = ("bridge", "cylinder", "triangle")
for x in map(json.loads, open(sys.argv[1])):
    if x.get("type") != "episode":
        print(x["eval_file"]); continue
    q = x["progress"]; n = lambda d: "".join((d[b] or "-")[-1] for b in B)
    print(x["episode"], x["status"], " ".join(q["block_colors"][b] for b in B), "| target", n(q["target_bin"]), "matcher", n(q["matcher_target_bin"]) if "matcher_target_bin" in q else "-", "placed", n(q["placed_in"]))
