import re
C = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
tot = 0; inall = 0; inblk = {b: 0 for b in C}; mx = 0
for name in ["toyblocks_v6_base", "toyblocks_v6_extra"]:
    t = open(f"stores/{name}/dataset.ttl").read()
    eps = {}
    for ep, ob, x, y in re.findall(r"episode/(\d+)/object/(\w+)/position> a cp:Position ;\s*cp:positionX ([\d.\-e]+) ;\s*cp:positionY ([\d.\-e]+)", t):
        eps.setdefault(int(ep), {})[ob] = (float(x), float(y))
    for e in eps.values():
        tot += 1; ok = True
        for b, (cx, cy) in C.items():
            dx, dy = abs(e[b][0] - cx), abs(e[b][1] - cy); mx = max(mx, dx, dy)
            inside = dx <= 0.03 and dy <= 0.03
            inblk[b] += inside; ok &= inside
        inall += ok
print("episodes", tot, "all 3 blocks inside eval ±3cm:", inall, f"({inall/tot:.0%})")
print({b: f"{n} ({n/tot:.0%})" for b, n in inblk.items()}, "max offset cm", round(mx*100, 2))
