#!/bin/bash
# usage: collect_result.sh RUN [RUN ...] : copy the Windows jsonl of finished rollouts (/c/pai/adv/RUN.log) to
# outputs/rollout/fix/RUN.jsonl, print the per-block breakdown and the failed episodes (failures are not listed for csp)
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
for n in "$@"; do j=$(command grep -a "per-episode log:" /c/pai/adv/$n.log | sed 's/.*rollout\\//; s/\r//'); cp "/c/pai/physical-ai26-course-project/outputs/rollout/$j" outputs/rollout/fix/$n.jsonl; echo "$n <- $j"; python3 notes/act/raw/advanced/sorting_breakdown.py outputs/rollout/fix/$n.jsonl | head -8
python3 - $n <<'P'
import json,sys
e=[x for x in map(json.loads,open(f"outputs/rollout/fix/{sys.argv[1]}.jsonl")) if x.get("type")=="episode"]
if "matcher_target_right" in e[0]["progress"]: print("matcher all right",sum(all(x["progress"]["matcher_target_right"]) for x in e),"/",len(e))
for x in e:
    if x["status"]!="succeeded" and "csp" not in sys.argv[1]:
        q=x["progress"]; print(" fail ep",x["episode"],x["status"],q["block_colors"],"target",list(q["target_bin"].values()),"placed",list(q["placed_in"].values()),"matcher",q.get("matcher_target_right"),"lift",q["lift_m"])
P
done
