import json, sys, statistics as st
print(f"{'run':28s} {'eps':>3s} {'succ':>4s} {'g_lift':>6s} {'g_z@grasp':>9s} {'g_xy@grasp':>10s} {'b_lift':>6s} {'r_lift':>6s}")
for p in sys.argv[1:]:
    eps=[json.loads(l) for l in open(p) if '"episode"' in l]
    eps=[e for e in eps if e.get("type")=="episode"]
    if not eps: continue
    o=lambda e,b: e["objects"][b]
    g=[o(e,"green_block") for e in eps]
    z=[x["hand_minus_obj_grasp"][2] for x in g if x.get("hand_minus_obj_grasp")]
    xy=[(x["hand_minus_obj_grasp"][0]**2+x["hand_minus_obj_grasp"][1]**2)**.5 for x in g if x.get("hand_minus_obj_grasp")]
    n=len(eps)
    print(f"{p.split('/')[-1][:-6]:28s} {n:3d} {sum(e['success'] for e in eps):4d} {sum(x['lifted'] for x in g):6d} {st.mean(z)*100:9.1f} {st.mean(xy)*100:10.2f} "
          f"{sum(o(e,'blue_block')['lifted'] for e in eps):6d} {sum(o(e,'red_block')['lifted'] for e in eps):6d}")
