"""Compare state machine diagnose runs (scripts/datagen/diagnose_state_machine.py JSONL) block by block.

For each run and block: success, missed / dropped counts, and the hand-minus-block offset (xy distance and z, cm)
at the end of align (pre-grasp hold, v3 only), just before the gripper closes ("pre-close": end of approach, or of
descend in v3) and at the end of grasp; finger width (cm) at the end of grasp and of lift.
Runs with the pre-grasp alignment also get a second line: the xy offset at the end of the approach that stops above
the block ("pre-align"), the xy distance the align phase moved the hand relative to the block ("corrected") and the
drawn approach perturbation length (v3b), all cm mean/max.
Every block also gets the hand height at the end of grasp (min / median / max) and, for runs that record them, the
steps the hand stood still right before the gripper closed and the longest still run in approach / align / descend
(median / max over episodes; a still hold is what a policy sees as an unchanging observation).

Usage: python3 compare_diagnose.py <run.jsonl> [<run.jsonl> ...]
"""

import json
import math
import os
import sys

BLOCKS = ("green_block", "blue_block", "red_block")


def load(path):
    header, eps = {}, []
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("type") == "header":
            header = rec
        elif rec.get("type") == "episode":
            eps.append(rec)
    return header, eps


def stats(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return "    -        "
    return f"{sum(values) / len(values) * 100:5.1f} / {max(values) * 100:4.1f}"


def offset_cols(eps, block, key):
    vecs = [e["objects"][block].get(key) for e in eps]
    vecs = [v for v in vecs if isinstance(v, list)]
    xy = [math.hypot(v[0], v[1]) for v in vecs]
    z = [v[2] for v in vecs]
    return stats(xy), stats(z)


def main(paths):
    for path in paths:
        header, eps = load(path)
        n = len(eps)
        print(f"\n== {os.path.basename(path)}  seed={header.get('seed')} num_envs={header.get('num_envs')}"
              f" overrides={header.get('overrides')}")
        print(f"   success {sum(e['success'] for e in eps)}/{n}")
        print("   block         miss drop | xy cm mean/max: align        pre-close     grasp"
              "        | z cm mean/max: align        pre-close    | width cm grasp / lift")
        for b in BLOCKS:
            missed = sum(not e["objects"][b]["in_box"] and not e["objects"][b]["lifted"] for e in eps)
            dropped = sum(not e["objects"][b]["in_box"] and e["objects"][b]["lifted"] for e in eps)
            a_xy, a_z = offset_cols(eps, b, "hand_minus_obj_align")
            p_xy, p_z = offset_cols(eps, b, "hand_minus_obj_approach")
            g_xy, _ = offset_cols(eps, b, "hand_minus_obj_grasp")
            wg = stats([e["objects"][b].get("width_grasp", float("nan")) for e in eps])
            wl = stats([e["objects"][b].get("width_lift", float("nan")) for e in eps])
            print(f"   {b:12s}  {missed:4d} {dropped:4d} |                {a_xy}  {p_xy}  {g_xy} "
                  f"|                {a_z}  {p_z} | {wg} / {wl}")
            objs = [e["objects"][b] for e in eps]
            if any(isinstance(o.get("hand_minus_obj_pre_align"), list) for o in objs):
                pa_xy, _ = offset_cols(eps, b, "hand_minus_obj_pre_align")
                corr = [math.hypot(o["hand_minus_obj_pre_align"][0] - o["hand_minus_obj_align"][0],
                                   o["hand_minus_obj_pre_align"][1] - o["hand_minus_obj_align"][1])
                        for o in objs if isinstance(o.get("hand_minus_obj_pre_align"), list)]
                pert = [math.hypot(*o["perturb_xy"]) for o in objs if isinstance(o.get("perturb_xy"), list)]
                print(f"   {'':12s}            | pre-align {pa_xy}  corrected {stats(corr)}  perturb {stats(pert)}")
            gz = sorted(o["hand_minus_obj_grasp"][2] * 100 for o in objs if isinstance(o.get("hand_minus_obj_grasp"), list))
            line = f"   {'':12s}            | grasp-end z cm min/median/max {gz[0]:.1f} / {gz[len(gz) // 2]:.1f} / {gz[-1]:.1f}"
            if "static_steps_pre_close" in objs[0]:
                sc = sorted(o["static_steps_pre_close"] for o in objs)
                sm = sorted(o["max_static_steps_pre_grasp"] for o in objs)
                line += (f"  static steps before close median/max {sc[len(sc) // 2]:.0f} / {sc[-1]:.0f}"
                         f"  longest static run before grasp {sm[len(sm) // 2]:.0f} / {sm[-1]:.0f}")
            if "max_static_steps_approach" in objs[0]:
                line += "  by phase median/max " + "  ".join(
                    f"{ph} {sorted(o[f'max_static_steps_{ph}'] for o in objs)[len(objs) // 2]:.0f}"
                    f"/{max(o[f'max_static_steps_{ph}'] for o in objs):.0f}"
                    for ph in ("approach", "align", "descend") if not math.isnan(objs[0][f"max_static_steps_{ph}"]))
            print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
